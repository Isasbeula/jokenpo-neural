import * as tf from '@tensorflow/tfjs';

import type { Jogada } from '../game/gameLogic';
import { extrairCaracteristicas } from './gestureDataset';
import type { AmostraGesto, PontoMao } from './gestureDataset';

const TOTAL_CARACTERISTICAS = 18;
const MINIMO_POR_GESTO = 15;
const EPOCAS = 80;

const ENDERECO_LOCAL = 'indexeddb://jokenpo-gestos-mlp-v1';

const ENDERECO_PUBLICO = '/modelos/jokenpo-gestos.json';

const JOGADAS: Jogada[] = ['pedra', 'papel', 'tesoura'];

export interface ResultadoTreinamento {
  totalAmostras: number;
  epocas: number;
  acuraciaTreinamento: number | null;
  perdaFinal: number | null;
}

export interface PrevisaoGesto {
  jogada: Jogada;
  confianca: number;
  probabilidades: {
    pedra: number;
    papel: number;
    tesoura: number;
  };
}

function compilarModelo(modelo: tf.LayersModel): void {
  modelo.compile({
    optimizer: tf.train.adam(0.003),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
}

function criarModelo(): tf.LayersModel {
  const modelo = tf.sequential();

  modelo.add(tf.layers.dense({
    inputShape: [TOTAL_CARACTERISTICAS],
    units: 32,
    activation: 'relu',
  }));

  modelo.add(tf.layers.dense({
    units: 16,
    activation: 'relu',
  }));

  modelo.add(tf.layers.dense({
    units: 3,
    activation: 'softmax',
  }));

  compilarModelo(modelo);
  return modelo;
}

function verificarArquitetura(modelo: tf.LayersModel): void {
  const dimensoesEntrada = modelo.inputs[0]?.shape;
  const dimensoesSaida = modelo.outputs[0]?.shape;

  const entradasCorretas =
    dimensoesEntrada?.[dimensoesEntrada.length - 1] === TOTAL_CARACTERISTICAS;
  const saidasCorretas =
    dimensoesSaida?.[dimensoesSaida.length - 1] === JOGADAS.length;

  if (!entradasCorretas || !saidasCorretas) {
    throw new Error(
      'Modelo incompatível: esperadas 18 entradas e 3 saídas.'
    );
  }
}

export class ModeloGestos {
  private modelo: tf.LayersModel;
  private treinado = false;
  private emTreinamento = false;

  constructor() {
    this.modelo = criarModelo();
  }

  async treinar(amostras: AmostraGesto[]): Promise<ResultadoTreinamento> {
    if (this.emTreinamento) {
      throw new Error('A rede neural já está sendo treinada.');
    }

    const validas = amostras.filter(amostra =>
      JOGADAS.includes(amostra.jogada) &&
      Array.isArray(amostra.caracteristicas) &&
      amostra.caracteristicas.length === TOTAL_CARACTERISTICAS &&
      amostra.caracteristicas.every(valor => Number.isFinite(valor))
    );

    for (const jogada of JOGADAS) {
      const quantidade = validas.filter(a => a.jogada === jogada).length;
      if (quantidade < MINIMO_POR_GESTO) {
        throw new Error(
          `São necessárias pelo menos ${MINIMO_POR_GESTO} amostras de ` +
          `${jogada}. Encontradas: ${quantidade}`
        );
      }
    }

    const entradas = validas.map(a => a.caracteristicas);
    const saidas = validas.map(a =>
      JOGADAS.map(jogada => jogada === a.jogada ? 1 : 0)
    );

    this.emTreinamento = true;
    let tensorEntradas: tf.Tensor2D | null = null;
    let tensorSaidas: tf.Tensor2D | null = null;

    try {
      tensorEntradas = tf.tensor2d(entradas, [entradas.length, TOTAL_CARACTERISTICAS]);
      tensorSaidas = tf.tensor2d(saidas, [saidas.length, JOGADAS.length]);

      const historico = await this.modelo.fit(tensorEntradas, tensorSaidas, {
        epochs: EPOCAS,
        batchSize: 16,
        shuffle: true,
        verbose: 0,
      });

      this.treinado = true;

      function ultimaMetrica(nome: string): number | null {
        const valores = historico.history[nome];
        if (!valores?.length) return null;
        const ultimo = valores[valores.length - 1];
        return typeof ultimo === 'number' ? ultimo : null;
      }

      return {
        totalAmostras: validas.length,
        epocas: EPOCAS,
        acuraciaTreinamento:
          ultimaMetrica('acc') ?? ultimaMetrica('accuracy'),
        perdaFinal: ultimaMetrica('loss'),
      };
    } finally {
      tensorEntradas?.dispose();
      tensorSaidas?.dispose();
      this.emTreinamento = false;
    }
  }

  prever(pontos: PontoMao[]): PrevisaoGesto | null {
    if (!this.treinado) return null;

    const caracteristicas = extrairCaracteristicas(pontos);
    if (!caracteristicas || caracteristicas.length !== TOTAL_CARACTERISTICAS) {
      return null;
    }

    const valores = tf.tidy(() => {
      const entrada = tf.tensor2d(
        [caracteristicas],
        [1, TOTAL_CARACTERISTICAS]
      );
      const saida = this.modelo.predict(entrada);

      if (Array.isArray(saida)) {
        throw new Error('Saída inesperada da rede neural.');
      }
      return Array.from(saida.dataSync());
    });

    const confianca = Math.max(...valores);
    const indice = valores.indexOf(confianca);

    return {
      jogada: JOGADAS[indice],
      confianca,
      probabilidades: {
        pedra: valores[0],
        papel: valores[1],
        tesoura: valores[2],
      },
    };
  }

  async salvar(): Promise<void> {
    if (this.emTreinamento) {
      throw new Error('Aguarde o treinamento terminar.');
    }
    if (!this.treinado) {
      throw new Error('É necessário treinar antes de salvar.');
    }


    const modelos = await tf.io.listModels();
    if (modelos[ENDERECO_LOCAL]) {
      await tf.io.removeModel(ENDERECO_LOCAL);
    }
    await this.modelo.save(ENDERECO_LOCAL);
    console.log('Modelo de gestos salvo neste navegador.');
  }

  async carregar(): Promise<boolean> {
    if (this.emTreinamento) {
      throw new Error('Não é possível carregar durante o treinamento.');
    }

    let modeloCarregado: tf.LayersModel | null = null;
    let origem: 'local' | 'publico' | null = null;

    
    try {
      const modelos = await tf.io.listModels();
      if (modelos[ENDERECO_LOCAL]) {
        const candidato = await tf.loadLayersModel(ENDERECO_LOCAL);
        try {
          verificarArquitetura(candidato);
          modeloCarregado = candidato;
          origem = 'local';
        } catch (erro) {
          candidato.dispose();
          throw erro;
        }
      }
    } catch (erro) {
      console.warn('Não foi possível carregar o modelo local:', erro);
    }

  
    if (!modeloCarregado) {
      try {
        const candidato = await tf.loadLayersModel(ENDERECO_PUBLICO);
        try {
          verificarArquitetura(candidato);
          modeloCarregado = candidato;
          origem = 'publico';
        } catch (erro) {
          candidato.dispose();
          throw erro;
        }
      } catch (erro) {
        console.warn('Não foi possível carregar o modelo público:', erro);
        return false;
      }
    }

    try {
      compilarModelo(modeloCarregado);
    } catch (erro) {
      modeloCarregado.dispose();
      throw erro;
    }

    this.modelo.dispose();
    this.modelo = modeloCarregado;
    this.treinado = true;

    if (origem === 'local') {
      console.log('Modelo de gestos carregado do IndexedDB local.');
    } else {
      console.log('Modelo de gestos carregado dos arquivos públicos do site.');
    }

    return true;
  }

  estaTreinado(): boolean {
    return this.treinado;
  }

  descartar(): void {
    this.modelo.dispose();
    this.treinado = false;
    
  }
}
