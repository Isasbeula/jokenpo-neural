import * as tf from '@tensorflow/tfjs';
import type { Jogada } from '../game/gameLogic';
import type { Probabilidades } from '../agent/intelligentAgent';

const JOGADAS: Jogada[] = ['pedra', 'papel', 'tesoura'];
const TAMANHO_HISTORICO = 3;
const ENTRADAS = TAMANHO_HISTORICO * JOGADAS.length;
const MINIMO_ADAPTACAO = 9;

interface Exemplo {
  entrada: number[];
  saida: number[];
}


interface PesoOriginal {
  formato: number[];
  valores: number[];
}

function codificarJogadas(historico: Jogada[]): number[] {
  return historico.flatMap(jogada =>
    JOGADAS.map(candidata => (jogada === candidata ? 1 : 0))
  );
}

function criarExemplos(sequencia: Jogada[]): Exemplo[] {
  const exemplos: Exemplo[] = [];

  for (let indice = TAMANHO_HISTORICO; indice < sequencia.length; indice++) {
    const anteriores = sequencia.slice(indice - TAMANHO_HISTORICO, indice);
    const proxima = sequencia[indice];

    exemplos.push({
      entrada: codificarJogadas(anteriores),
      saida: JOGADAS.map(jogada => (jogada === proxima ? 1 : 0)),
    });
  }

  return exemplos;
}


function criarExemplosSimulados(): Exemplo[] {
  const padroes: Jogada[][] = [];

 
  for (const jogada of JOGADAS) {
    padroes.push([jogada]);
  }

  
  for (const a of JOGADAS) {
    for (const b of JOGADAS) {
      if (a === b) continue;
      padroes.push([a, b]);
      padroes.push([a, a, b]);
      padroes.push([a, b, b]);
      padroes.push([a, a, b, b]);
    }
  }

  
  for (const a of JOGADAS) {
    for (const b of JOGADAS) {
      for (const c of JOGADAS) {
        if (a === b || a === c || b === c) continue;
        padroes.push([a, b, c]);
        padroes.push([a, a, b, b, c, c]);
        padroes.push([a, a, a, b, b, b, c, c, c]);
      }
    }
  }

  const exemplos: Exemplo[] = [];

  for (const padrao of padroes) {
   
    const sequencia = Array.from(
      { length: 27 },
      (_, indice) => padrao[indice % padrao.length]
    );
    exemplos.push(...criarExemplos(sequencia));
  }

  return exemplos;
}

export class RedeNeural {
  private modelo: tf.Sequential;
  private pesosOriginais: PesoOriginal[] | null = null;
  private preTreinada = false;
  private treinando = false;
  private descartada = false;
  private modeloLiberado = false;
  private promessaPreTreino: Promise<boolean> | null = null;

  constructor() {
    this.modelo = this.criarModelo();
  }

 
  private criarModelo(): tf.Sequential {
    const modelo = tf.sequential();

    modelo.add(tf.layers.dense({
      inputShape: [ENTRADAS],
      units: 24,
      activation: 'relu',
    }));

    modelo.add(tf.layers.dense({
      units: 12,
      activation: 'relu',
    }));

    modelo.add(tf.layers.dense({
      units: JOGADAS.length,
      activation: 'softmax',
    }));

    modelo.compile({
      optimizer: tf.train.adam(0.003),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });
    return modelo;
  }

 
  reiniciarParaNovoVisitante(): boolean {
    if (this.descartada || this.treinando || !this.preTreinada || !this.pesosOriginais) {
      return false;
    }

    const novoModelo = this.criarModelo();
    const pesos = this.pesosOriginais.map(peso =>
      tf.tensor(peso.valores, peso.formato)
    );

    try {
      novoModelo.setWeights(pesos);
    } catch (erro) {
      novoModelo.dispose();
      console.error('Não foi possível restaurar o pré-treinamento:', erro);
      return false;
    } finally {
      pesos.forEach(peso => peso.dispose());
    }

    const antigo = this.modelo;
    this.modelo = novoModelo;
    antigo.dispose();
    return true;
  }

  
  preTreinar(): Promise<boolean> {
    if (this.descartada) return Promise.resolve(false);
    if (this.preTreinada) return Promise.resolve(true);
    if (this.promessaPreTreino) return this.promessaPreTreino;

    this.promessaPreTreino = this.executarPreTreinamento();
    return this.promessaPreTreino;
  }

  private async executarPreTreinamento(): Promise<boolean> {
    const exemplos = criarExemplosSimulados();
    let entradas: tf.Tensor2D | null = null;
    let saidas: tf.Tensor2D | null = null;

    this.treinando = true;

    try {
      await tf.ready();
      if (this.descartada) return false;

      entradas = tf.tensor2d(exemplos.map(item => item.entrada));
      saidas = tf.tensor2d(exemplos.map(item => item.saida));

      await this.modelo.fit(entradas, saidas, {
        epochs: 20,
        batchSize: 32,
        shuffle: true,
        verbose: 0,
      });

      if (this.descartada) return false;

      
      this.pesosOriginais = tf.tidy(() =>
        this.modelo.getWeights().map(peso => ({
          formato: [...peso.shape],
          valores: Array.from(peso.dataSync()),
        }))
      );

      this.preTreinada = true;
      return true;
    } catch (erro) {
      console.error('Erro no pré-treinamento do agente:', erro);
      return false;
    } finally {
      entradas?.dispose();
      saidas?.dispose();
      this.treinando = false;
      this.promessaPreTreino = null;
      this.liberarSeDescartada();
    }
  }

  
  async treinar(historico: Jogada[]): Promise<boolean> {
    if (this.descartada) return false;
    if (historico.length < MINIMO_ADAPTACAO) return false;

    const pronta = await this.preTreinar();
    if (!pronta || this.descartada || this.treinando) return false;

    const exemplos = criarExemplos(historico.slice(-30));
    let entradas: tf.Tensor2D | null = null;
    let saidas: tf.Tensor2D | null = null;

    this.treinando = true;

    try {
      entradas = tf.tensor2d(exemplos.map(item => item.entrada));
      saidas = tf.tensor2d(exemplos.map(item => item.saida));

      await this.modelo.fit(entradas, saidas, {
        epochs: 5,
        batchSize: Math.min(8, exemplos.length),
        shuffle: true,
        verbose: 0,
      });

      return !this.descartada;
    } catch (erro) {
      console.error('Erro ao adaptar a rede neural:', erro);
      return false;
    } finally {
      entradas?.dispose();
      saidas?.dispose();
      this.treinando = false;
      this.liberarSeDescartada();
    }
  }

 
  prever(historico: Jogada[]): Probabilidades | null {
    if (this.descartada || !this.preTreinada || this.treinando) return null;
    if (historico.length < TAMANHO_HISTORICO) return null;

    const ultimas = historico.slice(-TAMANHO_HISTORICO);
    if (ultimas.some(jogada => !JOGADAS.includes(jogada))) return null;

    const valores = tf.tidy(() => {
      const entrada = tf.tensor2d([codificarJogadas(ultimas)], [1, ENTRADAS]);
      const saida = this.modelo.predict(entrada) as tf.Tensor;
      return Array.from(saida.dataSync());
    });

    
    const suavizados = valores.map(valor => 0.90 * valor + 0.10 / 3);
    const soma = suavizados.reduce((total, valor) => total + valor, 0);

    return {
      pedra: suavizados[0] / soma,
      papel: suavizados[1] / soma,
      tesoura: suavizados[2] / soma,
    };
  }

  estaTreinada(): boolean {
    return this.preTreinada && !this.descartada;
  }

  descartar(): void {
    this.descartada = true;
    this.pesosOriginais = null;
    this.liberarSeDescartada();
  }

  private liberarSeDescartada(): void {
    if (this.descartada && !this.treinando && !this.modeloLiberado) {
      this.modelo.dispose();
      this.modeloLiberado = true;
    }
  }
}
