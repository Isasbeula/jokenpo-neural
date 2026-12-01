
import {
  FilesetResolver,
  GestureRecognizer,
} from '@mediapipe/tasks-vision';

import type { Jogada } from '../game/gameLogic';

import type {
  PontoMao,
} from './gestureDataset';



export interface GestoDetectado {
  jogada: Jogada | null;
  confianca: number;
  nomeOriginal: string | null;
  metodo?: 'geometria' | 'mediapipe';

  
  pontos: PontoMao[] | null;

  
  pontosImagem: PontoMao[] | null;
}

type EstadoDedo =
  | 'estendido'
  | 'dobrado'
  | 'incerto';

interface AnaliseDedo {
  estado: EstadoDedo;
  anguloPIP: number;
  anguloDIP: number;
  proporcao: number;
  qualidade: number;
}

interface AnaliseGeometrica {
  jogada: Jogada | null;
  qualidade: number;
  dedos: {
    indicador: AnaliseDedo;
    medio: AnaliseDedo;
    anelar: AnaliseDedo;
    minimo: AnaliseDedo;
  };
}


const CONFIANCA_MINIMA = 0.55;

const FRAMES_ESTABILIZACAO = 3;

const INTERVALO_DIAGNOSTICO = 1500;


export function converterGestoParaJogada(
  nome: string
): Jogada | null {

  switch (nome) {
    case 'Closed_Fist':
      return 'pedra';

    case 'Open_Palm':
      return 'papel';

    case 'Victory':
      return 'tesoura';

    default:
      return null;
  }
}


function limitar(
  valor: number,
  minimo: number,
  maximo: number
): number {

  return Math.max(
    minimo,
    Math.min(maximo, valor)
  );
}

function distancia(
  a: PontoMao,
  b: PontoMao
): number {

  return Math.hypot(
    a.x - b.x,
    a.y - b.y,
    a.z - b.z
  );
}

function calcularAngulo(
  a: PontoMao,
  b: PontoMao,
  c: PontoMao
): number {

  const ab = [
    a.x - b.x,
    a.y - b.y,
    a.z - b.z,
  ];

  const cb = [
    c.x - b.x,
    c.y - b.y,
    c.z - b.z,
  ];

  const produto =
    ab[0] * cb[0] +
    ab[1] * cb[1] +
    ab[2] * cb[2];

  const normaAB = Math.hypot(...ab);
  const normaCB = Math.hypot(...cb);

  if (normaAB === 0 || normaCB === 0) {
    return 0;
  }

  const cos = limitar(
    produto / (normaAB * normaCB),
    -1,
    1
  );

  return Math.acos(cos) * 180 / Math.PI;
}

function analisarDedo(
  pontos: PontoMao[],
  mcp: number,
  pip: number,
  dip: number,
  tip: number
): AnaliseDedo {

  const anguloPIP = calcularAngulo(
    pontos[mcp],
    pontos[pip],
    pontos[dip]
  );

  const anguloDIP = calcularAngulo(
    pontos[pip],
    pontos[dip],
    pontos[tip]
  );

  const comprimento =
    distancia(pontos[mcp], pontos[pip]) +
    distancia(pontos[pip], pontos[dip]) +
    distancia(pontos[dip], pontos[tip]);

  if (comprimento < 0.000001) {
    return {
      estado: 'incerto',
      anguloPIP: 0,
      anguloDIP: 0,
      proporcao: 0,
      qualidade: 0,
    };
  }

  const proporcao =
    distancia(pontos[mcp], pontos[tip]) /
    comprimento;

  let estado: EstadoDedo = 'incerto';
  let qualidade = 0;

  if (
    anguloPIP >= 150 &&
    anguloDIP >= 135 &&
    proporcao >= 0.68
  ) {

    estado = 'estendido';

    qualidade = limitar(
      (
        (anguloPIP - 145) / 35 +
        (proporcao - 0.65) / 0.30
      ) / 2,
      0,
      1
    );

  } else if (
    anguloPIP <= 135 ||
    proporcao <= 0.58
  ) {

    estado = 'dobrado';

    qualidade = limitar(
      Math.max(
        (145 - anguloPIP) / 80,
        (0.70 - proporcao) / 0.40
      ),
      0,
      1
    );
  }

  return {
    estado,
    anguloPIP: Math.round(anguloPIP),
    anguloDIP: Math.round(anguloDIP),
    proporcao: Number(proporcao.toFixed(2)),
    qualidade,
  };
}

function analisarGeometria(
  pontos: PontoMao[]
): AnaliseGeometrica | null {

  if (pontos.length !== 21) {
    return null;
  }

  const indicador = analisarDedo(
    pontos, 5, 6, 7, 8
  );

  const medio = analisarDedo(
    pontos, 9, 10, 11, 12
  );

  const anelar = analisarDedo(
    pontos, 13, 14, 15, 16
  );

  const minimo = analisarDedo(
    pontos, 17, 18, 19, 20
  );

  const dedos = {
    indicador,
    medio,
    anelar,
    minimo,
  };

  const estados = Object.values(dedos);

  const estendidos = estados.filter(
    d => d.estado === 'estendido'
  ).length;

  const dobrados = estados.filter(
    d => d.estado === 'dobrado'
  ).length;

  const qualidade =
    estados.reduce(
      (soma, d) => soma + d.qualidade,
      0
    ) / 4;

  let jogada: Jogada | null = null;

  if (dobrados === 4) {

    jogada = 'pedra';

  } else if (estendidos === 4) {

    jogada = 'papel';

  } else if (
    indicador.estado === 'estendido' &&
    medio.estado === 'estendido' &&
    anelar.estado === 'dobrado' &&
    minimo.estado === 'dobrado'
  ) {

    jogada = 'tesoura';
  }

  return {
    jogada,
    qualidade,
    dedos,
  };
}

export class ReconhecedorMaos {

  private reconhecedor: GestureRecognizer | null =
    null;

  private ultimoCandidato: Jogada | null = null;

  private repeticoes = 0;

  private ultimoDiagnostico = 0;


  async inicializar(): Promise<void> {

    if (this.reconhecedor) {
      return;
    }

    const vision =
      await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm'
      );

    this.reconhecedor =
      await GestureRecognizer.createFromOptions(
        vision,
        {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/gesture_recognizer.task',
            delegate: 'CPU',
          },

          runningMode: 'VIDEO',

          numHands: 1,

          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        }
      );
  }

  private estabilizar(
    jogada: Jogada | null
  ): boolean {

    if (jogada === null) {
      this.ultimoCandidato = null;
      this.repeticoes = 0;
      return false;
    }

    if (jogada === this.ultimoCandidato) {
      this.repeticoes++;
    } else {
      this.ultimoCandidato = jogada;
      this.repeticoes = 1;
    }

    return this.repeticoes >=
      FRAMES_ESTABILIZACAO;
  }

  
  private registrarDiagnostico(
    pontos: PontoMao[] | null,
    nomeModelo: string | null,
    geometria: AnaliseGeometrica | null
  ): void {

    const agora = performance.now();

    if (
      agora - this.ultimoDiagnostico <
      INTERVALO_DIAGNOSTICO
    ) {
      return;
    }

    this.ultimoDiagnostico = agora;

    console.log(
      'DIAGNOSTICO MAO:',
      JSON.stringify({
        pontosDetectados:
          pontos?.length ?? 0,

        modeloOriginal: nomeModelo,

        resultadoGeometria:
          geometria?.jogada ?? 'inconclusivo',

        dedos: geometria?.dedos ?? null,
      })
    );
  }

 
  reconhecer(
    video: HTMLVideoElement
  ): GestoDetectado {

    if (!this.reconhecedor) {
      throw new Error(
        'Reconhecedor não inicializado.'
      );
    }

    if (video.readyState < 2) {
      this.estabilizar(null);

      return {
        jogada: null,
        confianca: 0,
        nomeOriginal: null,
        pontos: null,
        pontosImagem: null,
      };
    }

    const resultado =
      this.reconhecedor.recognizeForVideo(
        video,
        performance.now()
      );

    const categoria =
      resultado.gestures[0]?.[0];

    const nomeOriginal =
      categoria?.categoryName ?? null;

    const confiancaModelo =
      categoria?.score ?? 0;

    const jogadaModelo =
      nomeOriginal &&
      confiancaModelo >= CONFIANCA_MINIMA
        ? converterGestoParaJogada(nomeOriginal)
        : null;

    const pontosMundo =
      resultado.worldLandmarks?.[0];

    const landmarksImagem =
      resultado.landmarks?.[0];

    const pontosImagem: PontoMao[] | null =
      landmarksImagem?.length === 21
        ? landmarksImagem.map(p => ({
            x: p.x,
            y: p.y,
            z: p.z,
          }))
        : null;

    let pontos: PontoMao[] | null = null;

    if (pontosMundo?.length === 21) {

      pontos = pontosMundo.map(p => ({
        x: p.x,
        y: p.y,
        z: p.z,
      }));

    } else if (pontosImagem) {

      const proporcao =
        video.videoWidth /
        Math.max(video.videoHeight, 1);

      pontos = pontosImagem.map(p => ({
        x: p.x * proporcao,
        y: p.y,
        z: p.z * proporcao,
      }));
    }

    const geometria = pontos
      ? analisarGeometria(pontos)
      : null;

    let jogada: Jogada | null = null;

    let confianca = 0;

    let metodo: 'geometria' | 'mediapipe' =
      'mediapipe';

    if (geometria?.jogada) {

      jogada = geometria.jogada;

      confianca =
        0.70 + 0.25 * geometria.qualidade;

      metodo = 'geometria';

    } else if (jogadaModelo) {

      jogada = jogadaModelo;

      confianca = confiancaModelo;

      metodo = 'mediapipe';
    }

    this.registrarDiagnostico(
      pontos,
      nomeOriginal,
      geometria
    );

    const estavel = this.estabilizar(jogada);

    return {
      jogada: estavel ? jogada : null,

      confianca: estavel ? confianca : 0,

      nomeOriginal,
      metodo,

      pontos,

      pontosImagem,
    };
  }

  encerrar(): void {

    this.reconhecedor?.close();

    this.reconhecedor = null;
    this.ultimoCandidato = null;
    this.repeticoes = 0;
    this.ultimoDiagnostico = 0;
  }
}
