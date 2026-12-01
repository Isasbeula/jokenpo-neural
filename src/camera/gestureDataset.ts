import type { Jogada } from '../game/gameLogic';


export interface PontoMao {
  x: number;
  y: number;
  z: number;
}


export interface AmostraGesto {
  jogada: Jogada;
  caracteristicas: number[];
  data: number;
}


const CHAVE = 'jokenpo-dataset-v1';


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


function angulo(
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

  const cos = Math.max(
    -1,
    Math.min(1, produto / (normaAB * normaCB))
  );

  return Math.acos(cos) / Math.PI;
}


export function extrairCaracteristicas(
  pontos: PontoMao[]
): number[] | null {

  if (pontos.length !== 21) {
    return null;
  }

  if (
    pontos.some(
      p => !Number.isFinite(p.x) ||
           !Number.isFinite(p.y) ||
           !Number.isFinite(p.z)
    )
  ) {
    return null;
  }

  const caracteristicas: number[] = [];

  
  const dedos = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
  ];

  for (const [mcp, pip, dip, tip] of dedos) {

    const a = pontos[mcp];
    const b = pontos[pip];
    const c = pontos[dip];
    const d = pontos[tip];

    const comprimento =
      distancia(a, b) +
      distancia(b, c) +
      distancia(c, d);

    caracteristicas.push(
      angulo(a, b, c),
      angulo(b, c, d),
      comprimento > 0
        ? distancia(a, d) / comprimento
        : 0
    );
  }

  
  const comprimentoPolegar =
    distancia(pontos[1], pontos[2]) +
    distancia(pontos[2], pontos[3]) +
    distancia(pontos[3], pontos[4]);

  caracteristicas.push(
    angulo(pontos[1], pontos[2], pontos[3]),
    angulo(pontos[2], pontos[3], pontos[4]),
    comprimentoPolegar > 0
      ? distancia(pontos[1], pontos[4]) /
        comprimentoPolegar
      : 0
  );

 
  const escala = Math.max(
    distancia(pontos[0], pontos[9]),
    0.000001
  );

  caracteristicas.push(
    distancia(pontos[8], pontos[12]) / escala,
    distancia(pontos[16], pontos[20]) / escala,
    distancia(pontos[4], pontos[8]) / escala
  );

  return caracteristicas;
}


export function listarAmostras(): AmostraGesto[] {

  const dados = localStorage.getItem(CHAVE);

  if (!dados) {
    return [];
  }

  try {
    return JSON.parse(dados) as AmostraGesto[];
  } catch {
    return [];
  }
}


export function salvarAmostra(
  jogada: Jogada,
  pontos: PontoMao[]
): boolean {

  const caracteristicas =
    extrairCaracteristicas(pontos);

  if (!caracteristicas) {
    return false;
  }

  const amostra: AmostraGesto = {
    jogada,
    caracteristicas,
    data: Date.now(),
  };

  const amostras = listarAmostras();

  amostras.push(amostra);

  localStorage.setItem(
    CHAVE,
    JSON.stringify(amostras)
  );

  return true;
}


export function contarAmostras() {

  const amostras = listarAmostras();

  return {
    pedra: amostras.filter(
      a => a.jogada === 'pedra'
    ).length,

    papel: amostras.filter(
      a => a.jogada === 'papel'
    ).length,

    tesoura: amostras.filter(
      a => a.jogada === 'tesoura'
    ).length,

    total: amostras.length,
  };
}


export function limparAmostras(): void {
  localStorage.removeItem(CHAVE);
}
