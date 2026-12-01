export type Jogada = 'pedra' | 'papel' | 'tesoura';


export type Resultado = 'vitoria' | 'derrota' | 'empate';


export const JOGADAS: Jogada[] = [
  'pedra',
  'papel',
  'tesoura',
];


export const SIMBOLOS: Record<Jogada, string> = {
  pedra: '🪨',
  papel: '📄',
  tesoura: '✂️',
};


export function escolherJogadaAleatoria(): Jogada {
  const indice = Math.floor(Math.random() * JOGADAS.length);

  return JOGADAS[indice];
}


export function verificarResultado(
  humano: Jogada,
  computador: Jogada
): Resultado {

  
  if (humano === computador) {
    return 'empate';
  }

 
  const humanoVenceu =
    (humano === 'pedra' && computador === 'tesoura') ||
    (humano === 'papel' && computador === 'pedra') ||
    (humano === 'tesoura' && computador === 'papel');

  if (humanoVenceu) {
    return 'vitoria';
  }

 
  return 'derrota';
}


export function mensagemResultado(
  resultado: Resultado
): string {

  switch (resultado) {
    case 'vitoria':
      return 'Você venceu!';

    case 'derrota':
      return 'O computador venceu!';

    case 'empate':
      return 'Empate!';
  }
}
