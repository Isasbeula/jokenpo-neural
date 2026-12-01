import { useEffect, useMemo, useRef, useState } from 'react';

import { ModeloGestos } from './gestureModel';
import type { ResultadoTreinamento } from './gestureModel';
import { contarAmostras, listarAmostras } from './gestureDataset';
import type { PontoMao } from './gestureDataset';

interface Props {
  pontosAtuais: PontoMao[] | null;
}

function percentual(valor: number | null): string {
  return valor === null ? 'Indisponível' : `${(valor * 100).toFixed(2)}%`;
}

function descreverErro(erro: unknown): string {
  return erro instanceof Error ? erro.message : 'Erro desconhecido.';
}

export function GestureTrainingPanel({ pontosAtuais }: Props) {
  const modeloRef = useRef<ModeloGestos | null>(null);
  const treinamentoRef = useRef(false);
  const ativoRef = useRef(false);

  const [carregando, setCarregando] = useState(true);
  const [treinando, setTreinando] = useState(false);
  const [modeloPronto, setModeloPronto] = useState(false);
  const [resultado, setResultado] = useState<ResultadoTreinamento | null>(null);
  const [mensagem, setMensagem] = useState('Procurando modelo salvo...');
  const [erro, setErro] = useState<string | null>(null);

  const contagens = contarAmostras();


  useEffect(() => {
    let ativo = true;
    let carregamentoConcluido = false;
    ativoRef.current = true;

    const modelo = new ModeloGestos();
    modeloRef.current = modelo;

    async function recuperar() {
      try {
        const existe = await modelo.carregar();
        if (!ativo) return;

        setModeloPronto(existe);
        setMensagem(existe
          ? 'Modelo carregado do navegador.'
          : 'Nenhum modelo salvo. Execute o treinamento para começar.');
      } catch (falha) {
        if (!ativo) return;
        setModeloPronto(false);
        setMensagem('Não foi possível carregar o modelo salvo.');
        setErro(descreverErro(falha));
      } finally {
        carregamentoConcluido = true;
        if (ativo) setCarregando(false);
        else modelo.descartar();
      }
    }

    void recuperar();

    return () => {
      ativo = false;
      ativoRef.current = false;
      if (modeloRef.current === modelo) modeloRef.current = null;
      if (carregamentoConcluido) modelo.descartar();
      // Se o carregamento ainda está em curso, o finally descartará o modelo.
    };
  }, []);

  async function treinarModelo() {
    if (treinamentoRef.current || carregando) return;

    treinamentoRef.current = true;
    setTreinando(true);
    setErro(null);
    setResultado(null);
    setMensagem('Treinamento em andamento...');

    const amostras = listarAmostras();
    const novoModelo = new ModeloGestos();

    try {
      const dados = await novoModelo.treinar(amostras);

      if (!ativoRef.current) {
        novoModelo.descartar();
        return;
      }

      const anterior = modeloRef.current;
      modeloRef.current = novoModelo;
      anterior?.descartar();

      setResultado(dados);
      setModeloPronto(true);
      setMensagem('Treinamento concluído. Salvando o modelo...');

      try {
        await novoModelo.salvar();
        if (ativoRef.current) {
          setMensagem('Modelo treinado e salvo neste navegador.');
        }
      } catch (falhaSalvamento) {
        if (ativoRef.current) {
          setMensagem('Treinamento concluído, mas o salvamento falhou.');
          setErro(descreverErro(falhaSalvamento));
        }
      }
    } catch (falha) {
      novoModelo.descartar();
      if (ativoRef.current) {
        setErro(descreverErro(falha));
        setModeloPronto(modeloRef.current?.estaTreinado() ?? false);
        setMensagem('Não foi possível concluir o treinamento.');
      }
    } finally {
      treinamentoRef.current = false;
      if (ativoRef.current) setTreinando(false);
    }
  }

  const previsao = useMemo(() => {
    if (!modeloPronto || treinando || carregando) return null;
    if (!pontosAtuais || pontosAtuais.length !== 21) return null;
    const modelo = modeloRef.current;
    if (!modelo?.estaTreinado()) return null;

    try {
      return modelo.prever(pontosAtuais);
    } catch (falha) {
      console.error('Falha na previsão da rede de gestos:', falha);
      return null;
    }
  }, [pontosAtuais, modeloPronto, treinando, carregando]);

  return (
    <section className="treino-modelo">
      <header className="treino-cartao-cabecalho">
        <p className="treino-etapa">02 / CLASSIFICAÇÃO</p>
        <h2>Reconhecimento de gestos</h2>
        <p>Treine a rede responsável por identificar pedra, papel e tesoura a partir dos pontos da mão.</p>
      </header>

      <div className="treino-grupo" style={{ borderTop: 0, paddingTop: 15, marginTop: 0 }}>
        <h3>Dados disponíveis</h3>
        <div className="treino-modelo-estatistica">
          <div><span>Total de exemplos</span><strong>{contagens.total}</strong></div>
          <div><span>Distribuição</span><strong>{contagens.pedra} / {contagens.papel} / {contagens.tesoura}</strong></div>
        </div>
        <p className="treino-nota">Ordem da distribuição: pedra, papel e tesoura.</p>
      </div>

      <div className="treino-grupo">
        <h3>Estado do modelo</h3>
        <p className="treino-modelo-status-atual">
          {carregando ? 'Verificando modelo salvo...' : modeloPronto ? 'Modelo pronto para uso' : 'Treinamento necessário'}
        </p>
        <button type="button" className="treino-modelo-botao"
          disabled={carregando || treinando}
          onClick={() => void treinarModelo()}>
          {treinando ? 'Treinando...' : modeloPronto ? 'Treinar novamente' : 'Treinar modelo'}
        </button>
        <p className="treino-modelo-status" role="status">{mensagem}</p>
        {erro && <p className="treino-modelo-erro" role="alert">{erro}</p>}

        {resultado && (
          <div className="treino-linhas-dados" style={{ marginTop: 16 }}>
            <div><span>Exemplos utilizados</span><strong>{resultado.totalAmostras}</strong></div>
            <div><span>Épocas de treinamento</span><strong>{resultado.epocas}</strong></div>
            <div><span>Acurácia no treinamento</span><strong>{percentual(resultado.acuraciaTreinamento)}</strong></div>
            <div><span>Perda final</span><strong>{resultado.perdaFinal === null ? 'Indisponível' : resultado.perdaFinal.toFixed(4)}</strong></div>
          </div>
        )}
      </div>

      <div className="treino-grupo">
        <h3>Teste ao vivo</h3>
        {!modeloPronto ? (
          <p>Treine ou carregue o modelo para testar os gestos.</p>
        ) : !previsao ? (
          <p>Mostre uma mão para a câmera para visualizar a previsão.</p>
        ) : (
          <>
            <div className="treino-linhas-dados">
              <div><span>Gesto previsto</span><strong>{previsao.jogada.toUpperCase()}</strong></div>
              <div><span>Confiança</span><strong>{percentual(previsao.confianca)}</strong></div>
            </div>
            <div className="treino-modelo-probs" aria-label="Probabilidades previstas">
              {([
                ['Pedra', previsao.probabilidades.pedra],
                ['Papel', previsao.probabilidades.papel],
                ['Tesoura', previsao.probabilidades.tesoura],
              ] as const).map(([nome, valor]) => (
                <div key={nome}>
                  <div><span>{nome}</span><strong>{percentual(valor)}</strong></div>
                  <progress max={1} value={valor} />
                </div>
              ))}
            </div>
          </>
        )}
        <p className="treino-nota">A confiança não representa a taxa de acerto em pessoas desconhecidas.</p>
      </div>
    </section>
  );
}
