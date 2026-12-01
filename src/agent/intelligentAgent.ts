import type { Jogada } from '../game/gameLogic';

export interface Probabilidades {
  pedra: number;
  papel: number;
  tesoura: number;
}

export interface DecisaoAgente {
  jogada: Jogada;
  pontuacaoEsperada: number;
  estrategia: 'inteligente' | 'aleatoria';
}

function jogadaAleatoria(): Jogada {
  const opcoes: Jogada[] = ['pedra', 'papel', 'tesoura'];

  const indice = Math.floor(Math.random() * opcoes.length);

  return opcoes[indice];
}

export function escolherJogadaAgente(
  probabilidades: Probabilidades
): DecisaoAgente {

  const { pedra, papel, tesoura } = probabilidades;

 
  const valores = [pedra, papel, tesoura];

  const dadosValidos = valores.every(
    (valor) => Number.isFinite(valor) && valor >= 0
  );

  const total = pedra + papel + tesoura;

 
 if (!dadosValidos || !Number.isFinite(total) || total <= 0) {
    return {
      jogada: jogadaAleatoria(),
      pontuacaoEsperada: 0,
      estrategia: 'aleatoria',
    };
  }

  
  const pPedra = pedra / total;
  const pPapel = papel / total;
  const pTesoura = tesoura / total;


  const pontuacoes: Record<Jogada, number> = {
    pedra: pTesoura - pPapel,
    papel: pPedra - pTesoura,
    tesoura: pPapel - pPedra,
  };

  
  const maiorPontuacao = Math.max(
    ...Object.values(pontuacoes)
  );

  
  const melhoresJogadas = (
    Object.keys(pontuacoes) as Jogada[]
  ).filter(
    (jogada) =>
      Math.abs(
        pontuacoes[jogada] - maiorPontuacao
      ) < 0.000000001
  );

 
  const indice = Math.floor(
    Math.random() * melhoresJogadas.length
  );

  const melhorJogada = melhoresJogadas[indice];

  return {
    jogada: melhorJogada,
    pontuacaoEsperada: maiorPontuacao,
    estrategia: 'inteligente',
  };
}
