Jokenpô Neural
Jogo interativo de pedra, papel e tesoura com visão computacional, redes neurais e agente inteligente.
Sobre o projeto
O Jokenpô Neural é uma aplicação web que reconhece gestos manuais por webcam e utiliza inteligência artificial para escolher as jogadas do computador. O sistema combina classificação supervisionada de gestos, predição de padrões no histórico de partidas e tomada de decisão baseada em utilidade esperada.

O projeto foi desenvolvido para demonstração interativa e aplicação prática de conceitos de Redes Neurais Artificiais e Agentes Inteligentes.
Arquitetura e funcionamento
1. A webcam captura a imagem da mão do jogador.
2. O MediaPipe identifica os 21 pontos de referência (landmarks) da mão.
3. Uma rede neural MLP, implementada em TensorFlow.js, utiliza características extraídas desses pontos para classificar o gesto como pedra, papel ou tesoura.
4. O histórico das partidas alimenta uma segunda rede neural, responsável por estimar probabilidades das próximas escolhas do usuário.
5. Um agente inteligente utiliza estratégias aleatórias, estatísticas e preditivas, selecionando a jogada de maior utilidade esperada.
6. O sistema apresenta a jogada da IA, o resultado da rodada e o placar.
Fluxo simplificado
Webcam -> MediaPipe -> Características da mão -> MLP classificadora -> Gesto do jogador
Histórico de partidas -> MLP preditiva -> Probabilidades -> Agente inteligente -> Jogada da IA
Gesto do jogador + Jogada da IA -> Resultado da rodada -> Placar e histórico
Tecnologias
- React, TypeScript e Vite: interface e execução da aplicação web.
- MediaPipe: rastreamento da mão e extração dos pontos de referência.
- TensorFlow.js: treinamento e inferência dos modelos neurais no navegador.
- Vercel: hospedagem da aplicação.
Funcionalidades
- Reconhecimento de pedra, papel e tesoura por webcam.
- Partidas interativas com contagem JO–KEN–PO e placar.
- Estratégias de decisão aleatória, estatística e baseada em rede neural.
- Área de treinamento para coleta de amostras e avaliação do classificador.
- Interface responsiva para computadores e celulares.
- Alternância entre temas claro e escuro.
Como executar localmente
Pré-requisito: Node.js e npm instalados.
npm install
npm run dev
Abra o endereço informado pelo Vite no terminal (normalmente http://localhost:5173). Para testar em outro dispositivo na mesma rede local:
npm run dev -- --host
O navegador solicitará permissão para acessar a câmera. A webcam em dispositivos remotos normalmente requer HTTPS, disponível na versão publicada.
Testes e compilação
npm run build
Demonstração
Aplicação publicada: https://jokenpo-ia.vercel.app
Equipe
- Isabela Paulo do Nascimento — desenvolvimento e integração da aplicação.
Adicionar aqui os demais integrantes e as responsabilidades efetivas de cada pessoa antes da entrega.

Contexto acadêmico
Projeto desenvolvido para demonstração de redes neurais e agentes inteligentes em atividade acadêmica do curso de Engenharia de Software.