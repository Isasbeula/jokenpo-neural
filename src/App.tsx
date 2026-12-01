import { useEffect, useRef, useState } from 'react';

import {
  escolherJogadaAleatoria,
  verificarResultado,
  mensagemResultado,
  SIMBOLOS,
} from './game/gameLogic';
import type { Jogada, Resultado } from './game/gameLogic';

import { escolherJogadaAgente } from './agent/intelligentAgent';
import type {
  Probabilidades,
  DecisaoAgente,
} from './agent/intelligentAgent';

import { RedeNeural } from './neural/neuralNetwork';
import { ReconhecedorMaos } from './camera/handRecognition';
import type { GestoDetectado } from './camera/handRecognition';
import { ModeloGestos } from './camera/gestureModel';
import { GestureTrainingPanel } from './camera/GestureTrainingPanel';
import { salvarAmostra, contarAmostras } from './camera/gestureDataset';
import './App.css';

type TemaVisual = 'escuro' | 'claro';
const CHAVE_TEMA = 'jokenpo-ia-tema-v1';

function lerTemaSalvo(): TemaVisual {
  try {
    return window.localStorage.getItem(CHAVE_TEMA) === 'claro' ? 'claro' : 'escuro';
  } catch {
    return 'escuro';
  }
}

const AMOSTRAS_POR_LOTE = 10;
const INTERVALO_COLETA = 400;
const TEMPO_CONTAGEM = 3;
const CONFIANCA_MINIMA = 0.60;
const JANELA_ESTABILIDADE_MS = 1000;


const CONEXOES_MAO: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

type PontoImagem = { x: number; y: number; z?: number };


function obterPontosImagem(resultado: GestoDetectado | null): PontoImagem[] | null {
  if (!resultado) return null;

  const leitura = resultado as GestoDetectado & {
    pontosImagem?: PontoImagem[] | null;
    pontosNormalizados?: PontoImagem[] | null;
  };

  const candidatos = [
    leitura.pontosImagem,
    leitura.pontosNormalizados,
    resultado.pontos,
  ];

  for (const pontos of candidatos) {
    if (!pontos || pontos.length !== 21) continue;
    const validos = pontos.every(p =>
      Number.isFinite(p.x) && Number.isFinite(p.y) &&
      p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1
    );
    if (!validos) continue;

   
    const amplitudeX = Math.max(...pontos.map(p => p.x)) - Math.min(...pontos.map(p => p.x));
    const amplitudeY = Math.max(...pontos.map(p => p.y)) - Math.min(...pontos.map(p => p.y));
    if (amplitudeX < 0.08 || amplitudeY < 0.08) continue;
    if (pontos[0].x < 0.03 || pontos[0].y < 0.03) continue;

    return pontos;
  }

  return null;
}

function desenharEsqueletoMao(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  pontos: PontoImagem[] | null,
): void {
  const contexto = canvas.getContext('2d');
  if (!contexto) return;

  const dimensoes = canvas.getBoundingClientRect();
  const largura = dimensoes.width;
  const altura = dimensoes.height;
  if (largura <= 0 || altura <= 0) return;

  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const larguraFisica = Math.round(largura * pixelRatio);
  const alturaFisica = Math.round(altura * pixelRatio);

  if (canvas.width !== larguraFisica || canvas.height !== alturaFisica) {
    canvas.width = larguraFisica;
    canvas.height = alturaFisica;
  }

  contexto.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  contexto.clearRect(0, 0, largura, altura);

  if (!pontos || video.videoWidth === 0 || video.videoHeight === 0) return;


  const escala = Math.min(largura / video.videoWidth, altura / video.videoHeight);
  const larguraImagem = video.videoWidth * escala;
  const alturaImagem = video.videoHeight * escala;
  const margemX = (largura - larguraImagem) / 2;
  const margemY = (altura - alturaImagem) / 2;

  function projetar(ponto: PontoImagem): { x: number; y: number } {
    return {
     
      x: margemX + (1 - ponto.x) * larguraImagem,
      y: margemY + ponto.y * alturaImagem,
    };
  }

  contexto.lineWidth = 3;
  contexto.lineCap = 'round';
  contexto.lineJoin = 'round';
  contexto.strokeStyle = '#39ff72';
  contexto.shadowColor = 'rgba(57,255,114,.45)';
  contexto.shadowBlur = 5;

  for (const [indiceA, indiceB] of CONEXOES_MAO) {
    const a = projetar(pontos[indiceA]);
    const b = projetar(pontos[indiceB]);
    contexto.beginPath();
    contexto.moveTo(a.x, a.y);
    contexto.lineTo(b.x, b.y);
    contexto.stroke();
  }

  contexto.shadowBlur = 0;
  for (const ponto of pontos) {
    const p = projetar(ponto);
    contexto.fillStyle = '#ffffff';
    contexto.beginPath();
    contexto.arc(p.x, p.y, 5.3, 0, Math.PI * 2);
    contexto.fill();

    contexto.fillStyle = '#ff4357';
    contexto.beginPath();
    contexto.arc(p.x, p.y, 3.1, 0, Math.PI * 2);
    contexto.fill();
  }
}


type EstadoCamera = 'desligada' | 'iniciando' | 'ligada';
type ModoTela = 'feira' | 'treinamento';
type AbaTreinamento = 'coleta' | 'reconhecimento' | 'agente';
type FonteDecisao = 'aleatoria' | 'frequencia' | 'rede-neural';

type Rodada = {
  humano: Jogada;
  computador: Jogada;
  resultado: Resultado;
};

type ColetaAutomatica = {
  jogada: Jogada;
  quantidade: number;
  ultimoRegistro: number;
};

type LeituraNeural = {
  jogada: Jogada;
  confianca: number;
  instante: number;
};

function calcularProbabilidades(historico: Rodada[]): Probabilidades {
  let pedra = 1;
  let papel = 1;
  let tesoura = 1;

  for (const rodada of historico) {
    if (rodada.humano === 'pedra') pedra++;
    if (rodada.humano === 'papel') papel++;
    if (rodada.humano === 'tesoura') tesoura++;
  }

  const total = pedra + papel + tesoura;
  return {
    pedra: pedra / total,
    papel: papel / total,
    tesoura: tesoura / total,
  };
}

function porcentagem(valor: number): string {
  return `${(valor * 100).toFixed(1)}%`;
}


const ESTRATEGIAS_DA_IA: Record<FonteDecisao, { nome: string; explicacao: string }> = {
  aleatoria: {
    nome: 'Jogada aleatória',
    explicacao: 'A IA escolheu sem analisar seu histórico.',
  },
  frequencia: {
    nome: 'Análise estatística',
    explicacao: 'A IA analisou a frequência das suas jogadas.',
  },
  'rede-neural': {
    nome: 'Rede neural',
    explicacao: 'A IA previu sua próxima jogada.',
  },
};


const CAMADAS_NEURAIS = [
  [{ x: 46, y: 74 }, { x: 46, y: 124 }, { x: 46, y: 174 }, { x: 46, y: 224 }],
  [{ x: 126, y: 47 }, { x: 126, y: 88 }, { x: 126, y: 129 },
   { x: 126, y: 170 }, { x: 126, y: 211 }, { x: 126, y: 252 }],
  [{ x: 216, y: 59 }, { x: 216, y: 105 }, { x: 216, y: 151 },
   { x: 216, y: 197 }, { x: 216, y: 243 }],
  [{ x: 296, y: 99 }, { x: 296, y: 151 }, { x: 296, y: 203 }],
];

const CONEXOES_NEURAIS = CAMADAS_NEURAIS.slice(0, -1).flatMap(
  (camada, indice) => camada.flatMap((inicio, i) =>
    CAMADAS_NEURAIS[indice + 1].map((fim, j) => ({
      inicio,
      fim,
      id: `${indice}-${i}-${j}`,
    }))
  )
);

const PARTICULAS_NEURAIS = CONEXOES_NEURAIS.filter((_, i) => i % 5 === 2);

function RedeNeuralAnimada({ ativa }: { ativa: boolean }) {
  return (
    <div className={`feira-rede-visual${ativa ? ' feira-rede-visual--ativa' : ''}`}>
      <svg
        className="feira-rede-svg"
        viewBox="0 0 342 300"
        role="img"
        aria-label="Representação ilustrativa de rede neural com neurônios e conexões"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <radialGradient id="brilho-rede-ia">
            <stop offset="0%" stopColor="#647bff" stopOpacity="0.26" />
            <stop offset="100%" stopColor="#647bff" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="cor-conexao-ia" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#539fe7" />
            <stop offset="100%" stopColor="#ad8dff" />
          </linearGradient>
        </defs>

        <ellipse cx="172" cy="150" rx="160" ry="136" fill="url(#brilho-rede-ia)" />
        {CONEXOES_NEURAIS.map(({ inicio, fim, id }, indice) => (
          <line
            key={id}
            className="feira-rede-conexao"
            x1={inicio.x}
            y1={inicio.y}
            x2={fim.x}
            y2={fim.y}
            style={{ animationDelay: `${(indice % 11) * 0.12}s` }}
          />
        ))}

        {CAMADAS_NEURAIS.flatMap((camada, indice) =>
          camada.map((ponto, posicao) => (
            <g
              key={`${indice}-${posicao}`}
              className="feira-rede-neuronio"
              style={{ animationDelay: `${(indice * 3 + posicao) * 0.13}s` }}
            >
              <circle cx={ponto.x} cy={ponto.y} r="11" fill="#8295ff" opacity="0.12" />
              <circle cx={ponto.x} cy={ponto.y} r="5.5" fill="#a5c9ff" stroke="#d5e3ff" strokeWidth="1.2" />
              <circle cx={ponto.x - 1.4} cy={ponto.y - 1.5} r="1.8" fill="#ffffff" opacity="0.85" />
            </g>
          ))
        )}

        {ativa && PARTICULAS_NEURAIS.map(({ inicio, fim, id }, indice) => (
          <circle key={`particula-${id}`} r="2.4" fill="#e2e8ff" className="feira-rede-particula">
            <animateMotion
              dur={`${1.1 + (indice % 5) * 0.23}s`}
              begin={`${(indice % 7) * 0.19}s`}
              repeatCount="indefinite"
              path={`M ${inicio.x} ${inicio.y} L ${fim.x} ${fim.y}`}
            />
          </circle>
        ))}
      </svg>
    </div>
  );
}

function GestoFinalDaIa({ jogada }: { jogada: Jogada }) {
  const simbolos: Record<Jogada, string> = {
    pedra: '✊',
    papel: '✋',
    tesoura: '✌️',
  };

  return (
    <div className={`feira-gesto-final feira-gesto-final--${jogada}`} role="img" aria-label={`IA escolheu ${jogada}`}>
      <span className="feira-gesto-final-circulo" aria-hidden="true">
        <span className="feira-gesto-final-simbolo">{simbolos[jogada]}</span>
      </span>
      <span className="feira-gesto-final-nome">{jogada.toUpperCase()}</span>
    </div>
  );
}

function App() {
  
  const [modoTela, setModoTela] = useState<ModoTela>('feira');
  const [menuAberto, setMenuAberto] = useState(false);
  const [temaVisual, setTemaVisual] = useState<TemaVisual>(lerTemaSalvo);
  const [abaTreinamento, setAbaTreinamento] = useState<AbaTreinamento>('coleta');
 
  useEffect(() => {
    try {
      window.localStorage.setItem(CHAVE_TEMA, temaVisual);
    } catch {
     
    }
    document.documentElement.setAttribute('data-tema-jokenpo', temaVisual);
    return () => document.documentElement.removeAttribute('data-tema-jokenpo');
  }, [temaVisual]);

 
  const [historico, setHistorico] = useState<Rodada[]>([]);
  const [ultimaRodada, setUltimaRodada] = useState<Rodada | null>(null);
  const [ultimaDecisao, setUltimaDecisao] = useState<DecisaoAgente | null>(null);
  const [ultimaPrevisao, setUltimaPrevisao] = useState<Probabilidades | null>(null);
  const [fonteDecisao, setFonteDecisao] = useState<FonteDecisao | null>(null);
  const [vitorias, setVitorias] = useState(0);
  const [derrotas, setDerrotas] = useState(0);
  const [empates, setEmpates] = useState(0);
  const [treinando, setTreinando] = useState(false);
  const [preparandoRede, setPreparandoRede] = useState(true);
  const [statusRede, setStatusRede] = useState('Preparando a IA...');
  const redeRef = useRef<RedeNeural | null>(null);

  
  const [estadoCamera, setEstadoCamera] = useState<EstadoCamera>('desligada');
  const [gestoDetectado, setGestoDetectado] = useState<GestoDetectado | null>(null);
  const [erroCamera, setErroCamera] = useState<string | null>(null);
  const [pontosDetectados, setPontosDetectados] = useState(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);
 
  const canvasTreinamentoRef = useRef<HTMLCanvasElement | null>(null);
  const reconhecedorRef = useRef<ReconhecedorMaos | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const frameRef = useRef<number | null>(null);
  const sessaoCameraRef = useRef(0);
  const ultimaLeituraRef = useRef<GestoDetectado | null>(null);
  const tempoLeituraRef = useRef(0);

 
  const [contagens, setContagens] = useState(contarAmostras);
  const [mensagemColeta, setMensagemColeta] = useState('Nenhuma coleta iniciada.');
  const [coletaAtiva, setColetaAtiva] = useState<Jogada | null>(null);
  const [progressoColeta, setProgressoColeta] = useState(0);
  const coletaRef = useRef<ColetaAutomatica | null>(null);

  
  const modeloGestosRef = useRef<ModeloGestos | null>(null);
  const [capturaAtiva, setCapturaAtiva] = useState(false);
  const capturaAtivaRef = useRef(false);
  const [faseJokenpo, setFaseJokenpo] = useState<'JO' | 'KEN' | 'PO' | null>(null);
  const [mensagemCamera, setMensagemCamera] = useState(
    'Ligue a câmera e clique em Jogar para começar.'
  );
  const capturaTokenRef = useRef(0);
  const temporizadorRef = useRef<number | null>(null);
  const bloqueioCapturaRef = useRef(false);
  const leiturasNeuraisRef = useRef<LeituraNeural[]>([]);

  
  const jogarRef = useRef<(jogada: Jogada) => Promise<void>>(async () => {});

  
  useEffect(() => {
    const canvas = canvasTreinamentoRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const pontos = modoTela === 'treinamento' && estadoCamera === 'ligada'
      ? obterPontosImagem(gestoDetectado)
      : null;

    desenharEsqueletoMao(canvas, video, pontos);
  }, [modoTela, estadoCamera, gestoDetectado]);


  useEffect(() => {
    const rede = new RedeNeural();
    redeRef.current = rede;

    
    void rede.preTreinar().then(sucesso => {
      if (redeRef.current !== rede) return;
      setPreparandoRede(false);
      setStatusRede(sucesso
        ? 'Rede pré-treinada — pronta para a feira'
        : 'Pré-treinamento indisponível — usando estatística');
    }).catch(erro => {
      if (redeRef.current !== rede) return;
      console.error('Erro ao preparar a IA:', erro);
      setPreparandoRede(false);
      setStatusRede('Pré-treinamento indisponível — usando estatística');
    });

    return () => {
      sessaoCameraRef.current++;
      capturaTokenRef.current++;
      capturaAtivaRef.current = false;
      coletaRef.current = null;
      if (temporizadorRef.current !== null) {
        clearTimeout(temporizadorRef.current);
      }
      if (frameRef.current !== null) {
        cancelAnimationFrame(frameRef.current);
      }
      reconhecedorRef.current?.encerrar();
      streamRef.current?.getTracks().forEach(track => track.stop());
      modeloGestosRef.current?.descartar();
      modeloGestosRef.current = null;
      redeRef.current?.descartar();
      redeRef.current = null;
    };
  }, []);

  function cancelarCaptura(mensagem?: string) {
    capturaTokenRef.current++;
    capturaAtivaRef.current = false;
    bloqueioCapturaRef.current = false;
    leiturasNeuraisRef.current = [];
    if (temporizadorRef.current !== null) {
      clearTimeout(temporizadorRef.current);
      temporizadorRef.current = null;
    }
    setCapturaAtiva(false);
    setFaseJokenpo(null);
    if (mensagem) setMensagemCamera(mensagem);
  }

  function pararCamera() {
    sessaoCameraRef.current++;
    cancelarCaptura('Câmera desligada. A rodada não foi registrada.');

    if (coletaRef.current) {
      coletaRef.current = null;
      setColetaAtiva(null);
      setProgressoColeta(0);
      setMensagemColeta('Coleta interrompida. Amostras anteriores mantidas.');
    }

    if (frameRef.current !== null) {
      cancelAnimationFrame(frameRef.current);
      frameRef.current = null;
    }
    reconhecedorRef.current?.encerrar();
    reconhecedorRef.current = null;
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
    ultimaLeituraRef.current = null;
    tempoLeituraRef.current = 0;
    setPontosDetectados(0);
    setGestoDetectado(null);
    setEstadoCamera('desligada');
  }

  function processarColetaAutomatica(resultado: GestoDetectado, tempo: number) {
    const coleta = coletaRef.current;
    if (!coleta || tempo - coleta.ultimoRegistro < INTERVALO_COLETA) return;
    if (resultado.pontos?.length !== 21) return;

    try {
      if (!salvarAmostra(coleta.jogada, resultado.pontos)) return;
      coleta.ultimoRegistro = tempo;
      coleta.quantidade++;
      setProgressoColeta(coleta.quantidade);
      setContagens(contarAmostras());

      if (coleta.quantidade >= AMOSTRAS_POR_LOTE) {
        coletaRef.current = null;
        setColetaAtiva(null);
        setMensagemColeta(`Coleta de ${coleta.jogada} concluída: 10 amostras!`);
      }
    } catch (erro) {
      console.error('Erro na coleta:', erro);
      coletaRef.current = null;
      setColetaAtiva(null);
      setMensagemColeta('Erro ao salvar as amostras.');
    }
  }

  function registrarAmostra(jogada: Jogada) {
    const leitura = ultimaLeituraRef.current;
    const recente = performance.now() - tempoLeituraRef.current < 800;
    if (estadoCamera !== 'ligada' || coletaRef.current || capturaAtivaRef.current) return;
    if (!recente || leitura?.pontos?.length !== 21) {
      setMensagemColeta('Mostre a mão inteira para a webcam.');
      return;
    }
    try {
      if (!salvarAmostra(jogada, leitura.pontos)) {
        setMensagemColeta('Não foi possível salvar esta amostra.');
        return;
      }
      setContagens(contarAmostras());
      setMensagemColeta(`Uma amostra de ${jogada} foi salva.`);
    } catch (erro) {
      console.error('Erro ao salvar amostra:', erro);
      setMensagemColeta('Erro no armazenamento do navegador.');
    }
  }

  function iniciarColetaAutomatica(jogada: Jogada) {
    if (estadoCamera !== 'ligada' || coletaRef.current || capturaAtivaRef.current) return;
    coletaRef.current = {
      jogada,
      quantidade: 0,
      ultimoRegistro: -Infinity,
    };
    setColetaAtiva(jogada);
    setProgressoColeta(0);
    setMensagemColeta(`Coletando ${jogada}: mantenha o gesto e mova a mão levemente.`);
  }

  function cancelarColeta() {
    if (!coletaRef.current) return;
    coletaRef.current = null;
    setColetaAtiva(null);
    setProgressoColeta(0);
    setMensagemColeta('Coleta cancelada. Exemplos já salvos foram mantidos.');
  }

  
  function processarLeituraNeural(resultado: GestoDetectado) {
    if (!capturaAtivaRef.current) return;
    const modelo = modeloGestosRef.current;
    const agora = performance.now();
    leiturasNeuraisRef.current = leiturasNeuraisRef.current.filter(
      leitura => agora - leitura.instante <= JANELA_ESTABILIDADE_MS
    );
    if (!modelo || resultado.pontos?.length !== 21) return;

    const previsao = modelo.prever(resultado.pontos);
    if (!previsao || previsao.confianca < CONFIANCA_MINIMA) return;
    leiturasNeuraisRef.current.push({
      jogada: previsao.jogada,
      confianca: previsao.confianca,
      instante: agora,
    });
  }

  async function iniciarCamera() {
    if (estadoCamera !== 'desligada') return;
    const sessaoAtual = ++sessaoCameraRef.current;
    setEstadoCamera('iniciando');
    setErroCamera(null);
    let reconhecedorLocal: ReconhecedorMaos | null = null;

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Webcam indisponível neste navegador.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      if (sessaoCameraRef.current !== sessaoAtual) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error('Elemento de vídeo não encontrado.');
      video.srcObject = stream;
      await video.play();
      if (sessaoCameraRef.current !== sessaoAtual) return;

      const reconhecedor = new ReconhecedorMaos();
      reconhecedorLocal = reconhecedor;
      await reconhecedor.inicializar();
      if (sessaoCameraRef.current !== sessaoAtual) {
        reconhecedor.encerrar();
        return;
      }
      reconhecedorRef.current = reconhecedor;
      setEstadoCamera('ligada');
      let ultimaAnalise = 0;

      function analisarFrame(tempo: number) {
        if (sessaoCameraRef.current !== sessaoAtual) return;
        if (tempo - ultimaAnalise >= 180 && video !== null && video.readyState >= 2) {
          ultimaAnalise = tempo;
          try {
            const resultado = reconhecedor.reconhecer(video);
            setGestoDetectado(resultado);
            ultimaLeituraRef.current = resultado;
            tempoLeituraRef.current = performance.now();
            setPontosDetectados(resultado.pontos?.length ?? 0);
            processarColetaAutomatica(resultado, tempo);
            processarLeituraNeural(resultado);
          } catch (erro) {
            console.error('Erro no reconhecimento:', erro);
            pararCamera();
            setErroCamera('Erro ao analisar a imagem.');
            return;
          }
        }
        frameRef.current = requestAnimationFrame(analisarFrame);
      }
      frameRef.current = requestAnimationFrame(analisarFrame);
    } catch (erro) {
      if (sessaoCameraRef.current !== sessaoAtual) {
        reconhecedorLocal?.encerrar();
        return;
      }
      reconhecedorLocal?.encerrar();
      pararCamera();
      setErroCamera(erro instanceof Error ? erro.message : 'Erro ao iniciar câmera.');
    }
  }

  
  function concluirCaptura(token: number) {
    if (token !== capturaTokenRef.current) return;
    const agora = performance.now();
    const recente = agora - tempoLeituraRef.current < 650;
    const temMao = ultimaLeituraRef.current?.pontos?.length === 21;
    const leituras = leiturasNeuraisRef.current.filter(
      leitura => agora - leitura.instante <= JANELA_ESTABILIDADE_MS
    );

    capturaAtivaRef.current = false;
    bloqueioCapturaRef.current = false;
    leiturasNeuraisRef.current = [];
    temporizadorRef.current = null;
    setCapturaAtiva(false);
    setFaseJokenpo(null);

    if (!recente || !temMao || leituras.length < 3) {
      setMensagemCamera('Não consegui confirmar a mão. Mostre-a inteira e tente novamente.');
      return;
    }

    const contadores: Record<Jogada, number> = { pedra: 0, papel: 0, tesoura: 0 };
    for (const leitura of leituras) contadores[leitura.jogada]++;
    const escolha = (Object.keys(contadores) as Jogada[]).reduce(
      (a, b) => contadores[a] >= contadores[b] ? a : b
    );
    const minimo = Math.max(3, Math.ceil(leituras.length * 0.7));
    if (contadores[escolha] < minimo) {
      setMensagemCamera('Gesto instável. Mantenha a mesma posição durante a contagem.');
      return;
    }

    setMensagemCamera(`Jogada reconhecida: ${SIMBOLOS[escolha]} ${escolha.toUpperCase()}!`);
    void jogarRef.current(escolha);
  }

  async function iniciarJogadaCamera() {
    if (
      estadoCamera !== 'ligada' ||
      treinando ||
      preparandoRede ||
      coletaRef.current !== null ||
      bloqueioCapturaRef.current
    ) return;

    bloqueioCapturaRef.current = true;
    setCapturaAtiva(true);
    setFaseJokenpo(null);
    setMensagemCamera('Carregando a rede neural salva...');
    const token = ++capturaTokenRef.current;

    try {
      if (!modeloGestosRef.current) {
        const novoModelo = new ModeloGestos();
        try {
          const encontrado = await novoModelo.carregar();
          if (!encontrado) {
            throw new Error('Modelo não encontrado. Treine e salve a rede neural primeiro.');
          }
        } catch (erro) {
          novoModelo.descartar();
          throw erro;
        }
        if (token !== capturaTokenRef.current) {
          novoModelo.descartar();
          return;
        }
        modeloGestosRef.current = novoModelo;
      }

      if (token !== capturaTokenRef.current) return;
      capturaAtivaRef.current = true;
      leiturasNeuraisRef.current = [];
      setMensagemCamera('Mantenha o gesto durante JO, KEN e PO!');

      function iniciarContagem(segundos: number) {
        if (token !== capturaTokenRef.current) return;
        setFaseJokenpo(segundos === 3 ? 'JO' : segundos === 2 ? 'KEN' : 'PO');
        temporizadorRef.current = window.setTimeout(() => {
          if (token !== capturaTokenRef.current) return;
          if (segundos > 1) iniciarContagem(segundos - 1);
          else concluirCaptura(token);
        }, 1000);
      }

      iniciarContagem(TEMPO_CONTAGEM);
    } catch (erro) {
      if (token !== capturaTokenRef.current) return;
      cancelarCaptura(
        erro instanceof Error ? erro.message : 'Não foi possível usar a rede neural.'
      );
    }
  }

  async function jogar(escolhaHumano: Jogada) {
    if (treinando || preparandoRede) return;
    const jogadasAnteriores = historico.map(rodada => rodada.humano);
    let probabilidades = calcularProbabilidades(historico);
    let decisao: DecisaoAgente;
    let fonte: FonteDecisao;

    if (historico.length === 0) {
      decisao = {
        jogada: escolherJogadaAleatoria(),
        pontuacaoEsperada: 0,
        estrategia: 'aleatoria',
      };
      fonte = 'aleatoria';
    } else {
      
      const previsaoNeural = historico.length >= 3
        ? redeRef.current?.prever(jogadasAnteriores)
        : null;
      if (previsaoNeural) {
        probabilidades = previsaoNeural;
        fonte = 'rede-neural';
      } else {
        
        fonte = 'frequencia';
      }
      decisao = escolherJogadaAgente(probabilidades);
    }

    const resultado = verificarResultado(escolhaHumano, decisao.jogada);
    if (resultado === 'vitoria') setVitorias(v => v + 1);
    else if (resultado === 'derrota') setDerrotas(v => v + 1);
    else setEmpates(v => v + 1);

    const novaRodada: Rodada = {
      humano: escolhaHumano,
      computador: decisao.jogada,
      resultado,
    };
    const novoHistorico = [...historico, novaRodada];
    setUltimaRodada(novaRodada);
    setUltimaDecisao(decisao);
    setUltimaPrevisao(probabilidades);
    setFonteDecisao(fonte);
    setHistorico(novoHistorico);

    const total = novoHistorico.length;
    
    if (total >= 9 && (total - 9) % 3 === 0 && redeRef.current) {
      setTreinando(true);
      setStatusRede('Treinando rede neural...');
      try {
        const sucesso = await redeRef.current.treinar(
          novoHistorico.map(rodada => rodada.humano)
        );
        if (sucesso) setStatusRede('Rede adaptada ao visitante atual');
      } catch (erro) {
        console.error('Erro no treinamento do agente:', erro);
        setStatusRede('Erro no treinamento');
      } finally {
        setTreinando(false);
      }
    }
  }

  

  function reiniciarJogo() {
    if (treinando || preparandoRede) return;
    if (capturaAtivaRef.current || bloqueioCapturaRef.current) {
      cancelarCaptura('Partida reiniciada.');
    }

    
    const rede = redeRef.current;
    const restaurada = rede?.reiniciarParaNovoVisitante() ?? false;
    setStatusRede(restaurada
      ? 'Rede pré-treinada — novo visitante'
      : 'Rede indisponível — usando estatística');
    setVitorias(0);
    setDerrotas(0);
    setEmpates(0);
    setHistorico([]);
    setUltimaRodada(null);
    setUltimaDecisao(null);
    setUltimaPrevisao(null);
    setFonteDecisao(null);
    setMensagemCamera('Ligue a câmera e clique em Jogar para começar.');
    
  }

  function mudarModo(novoModo: ModoTela) {
    setMenuAberto(false);
    if (novoModo === modoTela) return;
    if (capturaAtivaRef.current || bloqueioCapturaRef.current) {
      cancelarCaptura('Jogada cancelada ao trocar de área.');
    }
    if (coletaRef.current) cancelarColeta();
    
    if (novoModo === 'feira') {
      modeloGestosRef.current?.descartar();
      modeloGestosRef.current = null;
    }
    setModoTela(novoModo);
  }


  
  const controleCamera = (
              <button
                type="button"
                className={`feira-camera-toggle${estadoCamera === 'ligada' ? ' feira-camera-toggle--ligada' : ''}`}
                role="switch"
                aria-checked={estadoCamera === 'ligada'}
                aria-label="Câmera"
                disabled={estadoCamera === 'iniciando'}
                onClick={() => {
                  if (estadoCamera === 'desligada') void iniciarCamera();
                  else pararCamera();
                }}
              >
                <span className="feira-camera-toggle-label">Câmera</span>
                <span className="feira-camera-toggle-trilho" aria-hidden="true">
                  <span className="feira-camera-toggle-bolinha" />
                </span>
                <span className="feira-camera-toggle-estado">{estadoCamera === 'ligada' ? 'ON' : 'OFF'}</span>
              </button>
  );

  return (
    <div className={`feira-app feira-app--${modoTela} feira-app--${temaVisual}`}>
      {menuAberto && (
        <button
          type="button"
          className="feira-menu-overlay"
          aria-label="Fechar menu"
          onClick={() => setMenuAberto(false)}
          style={{ position: 'fixed', inset: 0, zIndex: 40, background: 'rgba(0,0,0,.5)' }}
        />
      )}

      <aside
        id="feira-menu"
        className={`feira-sidebar${menuAberto ? ' feira-sidebar--aberta' : ''}`}
        aria-label="Navegação do jogo"
        aria-hidden={!menuAberto}
        style={{
          position: 'fixed', inset: '0 auto 0 0', zIndex: 50,
          width: 268, padding: 24,
          background: '#121B36', borderRight: '1px solid #35436C',
          transform: menuAberto ? 'translateX(0)' : 'translateX(-110%)',
          transition: 'transform .25s ease',
          visibility: menuAberto ? 'visible' : 'hidden',
        }}
      >
        <div className="feira-sidebar-cabecalho" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong>JOKENPÔ IA</strong>
          <button type="button" onClick={() => setMenuAberto(false)} aria-label="Fechar menu">✕</button>
        </div>
        <nav style={{ display: 'grid', gap: 12, marginTop: 32 }}>
          <button
            type="button"
            className={`feira-sidebar-link${modoTela === 'feira' ? ' ativo' : ''}`}
            aria-current={modoTela === 'feira' ? 'page' : undefined}
            onClick={() => mudarModo('feira')}
          >Área da feira</button>
          <button
            type="button"
            className={`feira-sidebar-link${modoTela === 'treinamento' ? ' ativo' : ''}`}
            aria-current={modoTela === 'treinamento' ? 'page' : undefined}
            onClick={() => mudarModo('treinamento')}
          >Área de treinamento</button>
        </nav>

        <div className="feira-sidebar-aparencia">
          <p className="feira-sidebar-aparencia-titulo">APARÊNCIA</p>
          <label className="feira-tema-controle" htmlFor="alternar-tema-jokenpo">
            <span className="feira-tema-texto">
              {temaVisual === 'escuro' ? 'Modo escuro' : 'Modo claro'}
            </span>
            <input
              id="alternar-tema-jokenpo"
              type="checkbox"
              role="switch"
              aria-label={temaVisual === 'claro' ? 'Desativar modo claro' : 'Ativar modo claro'}
              checked={temaVisual === 'claro'}
              onChange={evento => setTemaVisual(evento.target.checked ? 'claro' : 'escuro')}
            />
            <span className="feira-tema-trilho" aria-hidden="true">
              <span className="feira-tema-bolinha" />
            </span>
          </label>
          <p className="feira-tema-ajuda">Sua preferência fica salva neste navegador.</p>
        </div>
      </aside>

      <header
        className="feira-topbar"
        style={{ display: 'grid', gridTemplateColumns: 'minmax(48px,1fr) minmax(0,4fr) minmax(48px,1fr)', alignItems: 'center', gap: 12, padding: '18px 24px' }}
      >
        <button
          type="button"
          className="feira-menu-toggle"
          aria-label="Abrir menu de navegação"
          aria-controls="feira-menu"
          aria-expanded={menuAberto}
          onClick={() => setMenuAberto(true)}
        >☰</button>
        <h1 className="feira-slogan" style={{ margin: 0, textAlign: 'center', fontSize: 'clamp(1.15rem,2.7vw,2rem)' }}>
          Você é capaz de vencer a IA?
        </h1>
        <button
          type="button"
          className="feira-reiniciar"
          disabled={treinando || preparandoRede}
          onClick={reiniciarJogo}
          title="Zerar o placar e começar uma nova partida"
        >↻ <span>Reiniciar</span></button>
      </header>

      <main className="feira-conteudo" style={{ width: 'min(1200px, calc(100% - 32px))', margin: '24px auto' }}>
        {modoTela === 'treinamento' && (
          <div className="treino-cabecalho">
            <div>
              <p className="treino-sobretitulo">PAINEL DE DESENVOLVIMENTO</p>
              <h2>Área de treinamento</h2>
              <p>Gerencie os dados, acompanhe o reconhecimento e teste as decisões do agente.</p>
            </div>
            <nav className="treino-abas" aria-label="Seções do treinamento">
              <button type="button" className={abaTreinamento === 'coleta' ? 'ativo' : ''}
                aria-current={abaTreinamento === 'coleta' ? 'page' : undefined}
                onClick={() => setAbaTreinamento('coleta')}>Coleta de dados</button>
              <button type="button" className={abaTreinamento === 'reconhecimento' ? 'ativo' : ''}
                aria-current={abaTreinamento === 'reconhecimento' ? 'page' : undefined}
                onClick={() => setAbaTreinamento('reconhecimento')}>Reconhecimento</button>
              <button type="button" className={abaTreinamento === 'agente' ? 'ativo' : ''}
                aria-current={abaTreinamento === 'agente' ? 'page' : undefined}
                onClick={() => setAbaTreinamento('agente')}>Agente inteligente</button>
            </nav>
          </div>
        )}

        
        <div
          className={`feira-arena${modoTela === 'treinamento' ? ' feira-arena--treinamento' : ''}`}
          style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(min(100%,360px),1fr))', gap: 24, alignItems: 'stretch' }}
        >
          <section className="feira-card feira-card--pessoa" style={{ borderRadius: 22, padding: 24, background: '#141E38', border: '1px solid #35436C' }}>
            <div className="feira-card-titulo">
              {modoTela === 'feira' && <span className="feira-card-icone">◉</span>}
              <h2 style={{ margin: 0 }}>{modoTela === 'feira' ? 'VOCÊ' : 'Câmera e rastreamento'}</h2>
              {modoTela === 'feira' && (
                <div className="feira-camera-controles feira-camera-controles--cabecalho">
                  {controleCamera}
                </div>
              )}
            </div>
            <div
              className="feira-webcam-quadro"
              style={{ position: 'relative', overflow: 'hidden', borderRadius: 16, background: '#0B1023', minHeight: 270, display: 'grid', placeItems: 'center', margin: '20px 0' }}
            >
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                aria-label="Imagem da sua webcam"
                className="feira-video"
                style={{ display: estadoCamera === 'desligada' ? 'none' : 'block', width: '100%', maxHeight: 390, objectFit: 'cover', transform: 'scaleX(-1)' }}
              />
              
              {modoTela === 'treinamento' && estadoCamera !== 'desligada' && (
                <canvas
                  ref={canvasTreinamentoRef}
                  aria-label="Pontos e conexões detectados da mão"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    zIndex: 3,
                    pointerEvents: 'none',
                    borderRadius: 16,
                  }}
                />
              )}
              {estadoCamera === 'desligada' && <p className="feira-webcam-vazia">Câmera desligada</p>}
              {estadoCamera === 'iniciando' && <p className="feira-webcam-iniciando">Preparando câmera...</p>}
            </div>
           
            {modoTela === 'feira' && (
              <p className="feira-instrucao" aria-live="polite">{mensagemCamera}</p>
            )}
            {modoTela === 'treinamento' && (
              <div className="feira-camera-controles">
                {controleCamera}
              </div>
            )}
            {erroCamera && <p className="feira-erro" role="alert">{erroCamera}</p>}
            {modoTela === 'feira' ? (
              <div className="feira-acao-jogar">
                <button
                  type="button"
                  className="feira-botao-jogar"
                  disabled={estadoCamera !== 'ligada' || treinando || preparandoRede || coletaAtiva !== null || capturaAtiva}
                  onClick={() => void iniciarJogadaCamera()}
                >{capturaAtiva ? 'Preparando jogada...' : '▶ JOGAR'}</button>
              </div>
            ) : (
              <div className="treino-camera-status" aria-live="polite">
                <div><span>Gesto identificado</span><strong>{gestoDetectado?.jogada?.toUpperCase() ?? 'Não identificado'}</strong></div>
                <div><span>Pontos rastreados</span><strong>{pontosDetectados} de 21</strong></div>
                {pontosDetectados === 21 && !obterPontosImagem(gestoDetectado) && (
                  <p>O rastreamento 2D não está disponível nesta leitura.</p>
                )}
              </div>
            )}
          </section>

          
          {modoTela === 'feira' && faseJokenpo && (
            <div className="feira-jokenpo-centro" key={faseJokenpo} role="status" aria-live="assertive" aria-label={`Contagem: ${faseJokenpo}`}>
              <span className="feira-jokenpo-palavra">{faseJokenpo}</span>
            </div>
          )}

         
          {modoTela === 'feira' ? (
            <section className="feira-card feira-card--ia" style={{ borderRadius: 22, padding: 24, background: '#141E38', border: '1px solid #35436C' }}>
              <div className="feira-card-titulo">
                <span className="feira-card-icone">✦</span>
                <h2 style={{ margin: 0 }}>INTELIGÊNCIA ARTIFICIAL</h2>
              </div>
              <div
                className={`feira-ia-ilustracao${capturaAtiva ? ' feira-ia-ilustracao--pensando' : ''}`}
                style={{ minHeight: 310, display: 'grid', placeItems: 'center' }}
              >
               
                {!capturaAtiva && fonteDecisao && (
                  <div
                    role="status"
                    aria-live="polite"
                    style={{
                      position: 'absolute',
                      top: 0,
                      left: '50%',
                      transform: 'translateX(-50%)',
                      width: 'max-content',
                      maxWidth: '96%',
                      padding: 0,
                      background: 'transparent',
                      color: '#eaf0ff',
                      textAlign: 'center',
                      zIndex: 2,
                    }}
                  >
                    <div style={{ fontSize: '.69rem', fontWeight: 750, letterSpacing: '.10em', color: '#a9baf0' }}>
                      ESTRATÉGIA DA IA
                    </div>
                    <div style={{ fontSize: '1rem', fontWeight: 800, marginTop: 2 }}>
                      {ESTRATEGIAS_DA_IA[fonteDecisao].nome}
                    </div>
                  </div>
                )}
                {capturaAtiva || !ultimaRodada
                  ? <RedeNeuralAnimada ativa={capturaAtiva} />
                  : <GestoFinalDaIa jogada={ultimaRodada.computador} />
                }
              </div>
              <p className="feira-ia-legenda" style={{ textAlign: 'center' }}>
                {capturaAtiva ? 'IA processando a jogada...' : ultimaRodada ? `Escolha da IA: ${ultimaRodada.computador.toUpperCase()}` : 'Aguardando sua primeira jogada'}
              </p>
              {ultimaRodada && !capturaAtiva && (
                <p className="feira-resultado" aria-live="polite" style={{ textAlign: 'center', fontWeight: 700 }}>
                  {mensagemResultado(ultimaRodada.resultado)}
                </p>
              )}
            </section>
          ) : null}

         
          <section hidden={modoTela !== 'treinamento' || abaTreinamento !== 'coleta'}
            className="feira-card feira-card--amostras treino-cartao">
            <header className="treino-cartao-cabecalho">
              <p className="treino-etapa">01 / DADOS</p>
              <h2>Coleta de exemplos</h2>
              <p>Registre posições da mão para melhorar o conjunto de treinamento.</p>
            </header>
            <div className="treino-total-amostras">
              <div><span>Exemplos disponíveis</span><strong>{contagens.total}</strong></div>
              <div className="treino-contadores">
                <span>Pedra <strong>{contagens.pedra}</strong></span>
                <span>Papel <strong>{contagens.papel}</strong></span>
                <span>Tesoura <strong>{contagens.tesoura}</strong></span>
              </div>
            </div>
            <div className="treino-grupo">
              <h3>Coleta automática</h3>
              <p>Mostre um gesto e mantenha a posição enquanto dez exemplos são registrados.</p>
              <div className="treino-botoes">
                <button type="button" disabled={estadoCamera !== 'ligada' || coletaAtiva !== null || capturaAtiva}
                  onClick={() => iniciarColetaAutomatica('pedra')}>10 exemplos de pedra</button>
                <button type="button" disabled={estadoCamera !== 'ligada' || coletaAtiva !== null || capturaAtiva}
                  onClick={() => iniciarColetaAutomatica('papel')}>10 exemplos de papel</button>
                <button type="button" disabled={estadoCamera !== 'ligada' || coletaAtiva !== null || capturaAtiva}
                  onClick={() => iniciarColetaAutomatica('tesoura')}>10 exemplos de tesoura</button>
              </div>
              {coletaAtiva && (
                <div className="treino-progresso">
                  <p>Coletando {coletaAtiva}: <strong>{progressoColeta} de {AMOSTRAS_POR_LOTE}</strong></p>
                  <progress max={AMOSTRAS_POR_LOTE} value={progressoColeta} />
                  <button type="button" onClick={cancelarColeta}>Cancelar coleta</button>
                </div>
              )}
              <p className="treino-mensagem" role="status">{mensagemColeta}</p>
            </div>
            <div className="treino-grupo">
              <h3>Registro individual</h3>
              <p>Salve um exemplo de cada vez para registrar uma posição específica.</p>
              <div className="treino-botoes treino-botoes--secundario">
                <button type="button" disabled={estadoCamera !== 'ligada' || coletaAtiva !== null || capturaAtiva || pontosDetectados !== 21}
                  onClick={() => registrarAmostra('pedra')}>Adicionar pedra</button>
                <button type="button" disabled={estadoCamera !== 'ligada' || coletaAtiva !== null || capturaAtiva || pontosDetectados !== 21}
                  onClick={() => registrarAmostra('papel')}>Adicionar papel</button>
                <button type="button" disabled={estadoCamera !== 'ligada' || coletaAtiva !== null || capturaAtiva || pontosDetectados !== 21}
                  onClick={() => registrarAmostra('tesoura')}>Adicionar tesoura</button>
              </div>
            </div>
          </section>

          <section hidden={modoTela !== 'treinamento' || abaTreinamento !== 'agente'}
            className="feira-card treino-cartao treino-cartao--agente">
            <header className="treino-cartao-cabecalho">
              <p className="treino-etapa">03 / TOMADA DE DECISÃO</p>
              <h2>Agente inteligente</h2>
              <p>A rede prevê a próxima escolha e o agente seleciona a resposta.</p>
            </header>
            <div className="treino-grupo">
              <h3>Modelo de comportamento</h3>
              <p className="treino-estado-modelo">{statusRede}</p>
            </div>
            <div className="treino-grupo">
              <h3>Última decisão</h3>
              {ultimaDecisao && ultimaPrevisao ? (
                <>
                  <div className="treino-linhas-dados">
                    <div><span>Estratégia</span><strong>{fonteDecisao ? ESTRATEGIAS_DA_IA[fonteDecisao].nome : 'Não definida'}</strong></div>
                    <div><span>Escolha do agente</span><strong>{ultimaDecisao.jogada.toUpperCase()}</strong></div>
                  </div>
                  <h4>Probabilidades previstas</h4>
                  <div className="treino-probabilidades">
                    <div><span>Pedra</span><strong>{porcentagem(ultimaPrevisao.pedra)}</strong></div>
                    <div><span>Papel</span><strong>{porcentagem(ultimaPrevisao.papel)}</strong></div>
                    <div><span>Tesoura</span><strong>{porcentagem(ultimaPrevisao.tesoura)}</strong></div>
                  </div>
                </>
              ) : <p>Nenhuma rodada registrada nesta partida.</p>}
            </div>
            <div className="treino-grupo">
              <h3>Simular uma rodada</h3>
              <p>Use os botões para testar a decisão do agente sem fazer um gesto na câmera.</p>
              <div className="treino-botoes treino-botoes--secundario">
                <button type="button" disabled={treinando || preparandoRede || capturaAtiva} onClick={() => void jogar('pedra')}>Pedra</button>
                <button type="button" disabled={treinando || preparandoRede || capturaAtiva} onClick={() => void jogar('papel')}>Papel</button>
                <button type="button" disabled={treinando || preparandoRede || capturaAtiva} onClick={() => void jogar('tesoura')}>Tesoura</button>
              </div>
            </div>
            <div className="treino-grupo">
              <h3>Histórico da partida</h3>
              <p className="treino-historico">{historico.length === 0 ? 'Ainda não há jogadas.' : historico.map(rodada => rodada.humano).join('  ·  ')}</p>
            </div>
          </section>

          <div hidden={modoTela !== 'treinamento' || abaTreinamento !== 'reconhecimento'}
            className="feira-painel-rede treino-coluna-reconhecimento">
            <GestureTrainingPanel pontosAtuais={modoTela === 'treinamento' && abaTreinamento === 'reconhecimento' ? gestoDetectado?.pontos ?? null : null} />
          </div>

        </div>

        {modoTela === 'feira' ? (
          <>
            <section className="feira-placar" aria-label="Placar da partida" style={{ marginTop: 24, display: 'flex', gap: 18, justifyContent: 'center', alignItems: 'center', flexWrap: 'wrap', padding: 20, background: '#141E38', borderRadius: 18 }}>
              <div className="feira-placar-item"><span>VOCÊ</span><strong>{vitorias}</strong></div>
              <div className="feira-placar-item"><span>EMPATES</span><strong>{empates}</strong></div>
              <div className="feira-placar-item"><span>IA</span><strong>{derrotas}</strong></div>
            </section>
            <p className="feira-rodada">Rodada {historico.length + 1}</p>
          </>
        ) : null}
      </main>
    </div>
  );
}

export default App;
