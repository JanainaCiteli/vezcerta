# VezCerta

**A vez certa para quem não pode esperar.**

O VezCerta apoia a **regulação ambulatorial do SUS** em dois problemas da atenção especializada: as **faltas dos pacientes**, que desperdiçam vagas de especialista, e a **fila de espera que não respeita a gravidade**. Ele faz três coisas:

1. mede onde as faltas e os atrasos se concentram;
2. **prevê quais agendamentos têm maior chance de terminar em falta**;
3. organiza a **fila de prioridade** pelo risco clínico e pelo prazo de cada paciente.

> ⚠️ **Todos os dados do projeto são 100% fictícios**, gerados por script (`preparacao/gerar_dados_ficticios.py`). Não há nenhum nome, CPF ou informação de saúde real. O VezCerta é uma ferramenta de **apoio à gestão**: não faz diagnóstico e **não substitui a avaliação de um profissional de saúde**.

| | Link |
|---|---|
| **Projeto no ar (HostGator)** | https://janainaalexandracite1797375384290.1400095.meusitehostgator.com.br/ |
| **API complementar (Render)** | https://vezcerta-api.onrender.com/docs |
| **Código** | https://github.com/JanainaCiteli/vezcerta |

O projeto **roda inteiro na HostGator**: o painel, os dados e o modelo de previsão funcionam direto no navegador. A API no Render é um complemento para integração com outros sistemas. Ela usa o plano gratuito, que "adormece" sem uso, e o primeiro acesso pode levar cerca de 1 minuto.

---

## 1. O problema de saúde pública

O ponto mais travado do SUS é a **atenção especializada**: o paciente passa pela atenção primária, mas espera meses por um especialista, um exame ou uma cirurgia eletiva.

- Em 2024, a espera média por consulta com especialista no SUS foi de **57 dias**, segundo dados do Ministério da Saúde obtidos via Lei de Acesso à Informação.
- Na rede municipal do Rio de Janeiro, a fila do Sisreg chegou a cerca de **1 milhão de pedidos** de exames, e o tempo médio para conseguir consulta ou exame subiu de 75 dias, em 2023, para **122 dias**, segundo reportagens da BandNews.
- Em São Paulo, uma auditoria do **TCE-SP** apontou que a fila estadual por consultas subiu de 1,28 milhão para **1,65 milhão de pedidos** entre janeiro de 2025 e junho de 2026. Nas 10 especialidades mais procuradas, **21,6% dos pacientes faltaram**, chegando a **26,7% em dermatologia**. Dos 51 municípios avaliados, **33 não tinham processo organizado para lidar com as faltas** e as vagas não aproveitadas.
- O tema está na agenda pública: o programa federal **Agora Tem Especialistas** e o **PL 410/2026**, que propõe prazo máximo de 30 dias para consultas com especialistas e exames de média complexidade.

Ou seja: enquanto a fila cresce, **cerca de uma em cada cinco vagas é perdida porque o paciente não comparece**, como mostrou a auditoria paulista. Cada falta é uma consulta que outra pessoa da fila poderia ter usado.

## 2. A base fictícia e o que ela mostra

Para respeitar a privacidade, o projeto usa uma **base fictícia** no mesmo formato de uma central de regulação (SISREG). Ela tem **423.522 agendamentos** de **140 mil pacientes inventados**, de 2023 a 2025.

As regras do gerador são **hipóteses escolhidas pela autora** para deixar a base plausível. A taxa geral de faltas (cerca de 22%) segue a ordem de grandeza da auditoria do TCE-SP. As regras são:
- especialidades com mais faltas;
- jovens faltando mais;
- pacientes de primeira vez faltando mais que os de retorno;
- pacientes com um "hábito" individual de faltar;
- casos graves (vermelho) atendidos mais rápido que os eletivos (azul);
- ginecologia e mamografia só para pacientes do sexo feminino.

> **Importante:** como a base é simulada, os indicadores abaixo reproduzem as regras do gerador. Eles demonstram o funcionamento do painel e do método, e **não são descobertas sobre a realidade**.

| Indicador (base fictícia) | Resultado |
|---|---|
| Agendamentos que terminaram em **falta** | **80.385** (22,7%) |
| Especialidades com mais faltas | Ultrassonografia **32,8%** · Nutrição **31,1%** · Dermatologia **30,0%** · Psicologia **28,9%** |
| Especialidades com menos faltas | Oftalmologia **13,4%** · Fisioterapia **14,7%** |
| Faltas na **primeira vez** × no **retorno** | **23,8%** × 15,2% |
| Faixa etária que mais falta | **15–29 anos (29,7%)**. Acima de 60 anos, cerca de 19% |
| Solicitações classificadas como **AZUL** (menor risco) | **80,1%** |
| Fila na data de referência (05/01/2026) | **17.827** aguardando, **1.008 (6%) fora do prazo**. Os casos vermelhos esperam 13 dias na mediana; os pedidos azuis antigos são os que ficam esquecidos |

## 3. A solução

```
 Agendamentos ──► Indicadores ──► Previsão de falta ──► Ação
                  (onde estão     (quem tem maior       (confirmação por WhatsApp/SMS
                   faltas e        chance de faltar)     e realocação da vaga para o
                   atrasos)                              próximo da fila de prioridade)
```

### 3.1 Previsão de faltas
Um modelo de **regressão logística** estima a chance de cada agendamento terminar em falta. Ele usa apenas informações disponíveis **no momento de agendar**:

- especialidade e tipo de procedimento;
- classificação de risco;
- faixa etária e sexo;
- tipo de vaga (primeira vez ou retorno);
- **histórico de faltas do próprio paciente**.

A ação recomendada depende do nível de risco:

| Nível de risco de falta | Ação recomendada |
|---|---|
| **Alto** (20% de maior risco) | Pedido de confirmação por **WhatsApp ou SMS** 72h antes ("responda SIM ou NÃO"). Sem resposta, novo envio. Se ainda não houver confirmação, **a vaga é oferecida ao próximo da fila de prioridade**. |
| **Médio** | Lembrete por WhatsApp ou SMS 48h e 24h antes, com opção de desmarcar. |
| **Baixo** | Lembrete padrão 24h antes. |

### 3.2 Fila de prioridade por risco e prazo
O projeto adota um prazo máximo de espera para cada classificação de risco: **vermelho 30 dias, amarelo 90, verde 180 e azul 365**. São **valores de referência do projeto**, não prazos oficiais, e podem ser ajustados por cada central de regulação.

A fila é ordenada por:

> **índice de prioridade = dias de espera ÷ prazo do risco**

Assim, sobe para o topo quem está há mais tempo **em relação ao que poderia esperar**, e não só quem chegou primeiro.

## 4. Desempenho do modelo

O modelo foi treinado com agendamentos de **2023–2024** e testado em **2025**, com dados que ele nunca viu, simulando o uso real. Como a base é fictícia, essas métricas mostram que o método recupera os padrões do gerador. Numa central real, os números precisam ser medidos de novo.

| Métrica | Resultado |
|---|---|
| AUC | **0,66** (um modelo de árvores mais complexo também chegou a 0,66) |
| Faltas alcançadas ao focar nos **20% de maior risco** | **34%** das faltas, contra 20% escolhendo ao acaso |
| Taxa de falta nesse grupo | **38%**, contra 22% na média |
| Fatores que mais pesam | especialidade, histórico de faltas do paciente, faixa etária, tipo de vaga |

**Como ler esse resultado:** o modelo não "adivinha" quem vai faltar. Ele indica **onde concentrar o esforço de confirmação**. Escolhemos a regressão logística porque o desempenho é igual ao do modelo de árvores e ela é **explicável**: o painel mostra os fatores que aumentam ou reduzem o risco de cada agendamento. Ela também é **leve**: o cálculo roda direto no navegador, na HostGator, sem servidor de machine learning.

## 5. Impacto esperado

> Numa rede com 1 em cada 5 vagas perdidas, evitar 1 em cada 4 faltas devolve à fila **5% de todas as consultas**, **sem contratar novos profissionais**. Na base fictícia, isso daria **cerca de 6.700 atendimentos a mais por ano**.

| Quem | Como o VezCerta ajuda |
|---|---|
| **Regulador** | Fila ordenada por risco e prazo, com quem está fora do prazo em destaque |
| **Unidade de saúde** | Lista de agendamentos com alto risco de falta, para confirmar por WhatsApp ou SMS e realocar a vaga |
| **Gestor** | Indicadores de absenteísmo e de atraso por especialidade, idade e risco |
| **Paciente** | Mais chance de ser atendido **na vez certa**, conforme a gravidade |

Princípios do SUS atendidos: **equidade** (prioridade pela necessidade clínica) e **eficiência** no uso de recursos públicos. O projeto também se alinha ao **ODS 3**: saúde e bem-estar.

## 6. Arquitetura e tecnologias

```
 SEU COMPUTADOR                         HOSTGATOR (projeto no ar)          RENDER (complemento)
 ┌──────────────────────────────┐      ┌───────────────────────────┐      ┌──────────────────────┐
 │ gerar_dados_ficticios.py     │      │ index.html + dados.js     │      │ API FastAPI          │
 │   ↓ base fictícia (parquet)  │ git  │ • gráficos e fila         │ ───► │ /prever-falta, /fila │
 │ preparar_dados.py            │ ───► │ • simulador (modelo roda  │      │ /docs (Swagger)      │
 │   ↓ resumos + modelo (JSON)  │      │   no navegador)           │      └──────────────────────┘
 └──────────────────────────────┘      └───────────────────────────┘
```

- **Dados e ML:** Python, Polars, scikit-learn (regressão logística, com comparação com um modelo de árvores).
- **Painel:** HTML, CSS e JavaScript puro, com gráficos SVG próprios e sem dependências externas. Publicado na **HostGator** pelo Git do cPanel (`.cpanel.yml`).
- **API:** FastAPI com autenticação JWT, publicada no **Render** (`render.yaml`).
- **IA generativa:** o desenvolvimento contou com apoio do Claude (Anthropic).

```
vezcerta/
├── preparacao/
│   ├── gerar_dados_ficticios.py   # cria a base fictícia
│   ├── preparar_dados.py          # gera indicadores, fila e modelo
│   └── requirements-dados.txt
├── api/
│   ├── main.py                    # API FastAPI
│   └── dados/                     # arquivos gerados (dados fictícios agregados)
├── dashboard/
│   ├── index.html                 # painel
│   ├── dados.js                   # dados gerados para o painel
│   └── config.js                  # endereço da API
├── .cpanel.yml                    # publicação na HostGator
├── render.yaml                    # publicação no Render
└── requirements.txt               # dependências da API
```

## 7. API

| Método | Rota | Acesso | Descrição |
|---|---|---|---|
| GET | `/healthz` | público | Status da API |
| GET | `/indicadores` | público | Números gerais |
| GET | `/faltas` | público | Faltas por especialidade, idade, risco, tipo de vaga e sexo |
| GET | `/evolucao` | público | Série mensal de solicitações e faltas |
| GET | `/modelo` | público | Métricas e fatores do modelo |
| GET | `/opcoes` | público | Valores aceitos em `/prever-falta` |
| POST | `/prever-falta` | público | Chance de falta de um agendamento e ação recomendada |
| POST | `/token` | público | Login: devolve um token JWT |
| GET | `/fila` | **JWT** | Fila de prioridade, com filtros por risco e especialidade |

**Exemplo de previsão:**

```bash
curl -X POST https://vezcerta-api.onrender.com/prever-falta \
  -H "Content-Type: application/json" \
  -d '{"especialidade":"ULTRASSONOGRAFIA","procedimento_tipo":"EXAME","risco":"AMARELO",
       "faixa_etaria":"15-29","sexo":"FEMININO","tipo_vaga":"PRIMEIRA VEZ",
       "agendamentos_anteriores":4,"faltas_anteriores":2}'
```

**Acesso à fila:** o usuário de avaliação é `avaliador` e a senha é `vezcerta2026`. Envie `{"usuario":"avaliador","senha":"vezcerta2026"}` para `POST /token` e cole o token no botão *Authorize* do `/docs`.

## 8. Como executar

**Pré-requisito:** Python 3.10 ou mais recente.

```bash
python -m venv .venv
.venv\Scripts\activate                       # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r preparacao/requirements-dados.txt
python preparacao/gerar_dados_ficticios.py   # cria db_ficticio/
python preparacao/preparar_dados.py          # gera api/dados/ e dashboard/dados.js

pip install -r requirements.txt
uvicorn api.main:app --reload                # API em http://127.0.0.1:8000/docs
```

Para ver o painel, abra `dashboard/index.html` no navegador.

## 9. Publicação

- **HostGator:** cPanel → *Git Version Control* → clonar este repositório → *Implantar commit HEAD*. O `.cpanel.yml` copia o painel para a `public_html`.
- **Render:** *New → Blueprint* com este repositório. O `render.yaml` cria a API no plano gratuito.

## 10. Privacidade e limitações

- **Dados fictícios:** a base é gerada por sorteio. Nenhum registro corresponde a uma pessoa real.
- **Limitações:**
  - os resultados do modelo valem para a base fictícia;
  - numa rede real, o modelo precisa ser retreinado com os dados da central de regulação, respeitando a LGPD;
  - os prazos por classificação de risco (30, 90, 180 e 365 dias) são valores de referência do projeto;
  - o VezCerta recomenda a ação (confirmação por WhatsApp ou SMS), mas não envia mensagens: o envio depende da integração com o sistema de cada central.
- **Aviso:** o VezCerta não faz diagnóstico e não substitui a avaliação de um profissional de saúde. A classificação de risco clínico continua sendo responsabilidade da equipe de regulação.

## Referências

- [Valor Saúde: a crise das filas no SUS (mar/2025)](https://valoresaude.substack.com/p/a-crise-das-filas-no-sus-uma-espera): espera média de 57 dias em 2024, dados do Ministério da Saúde via LAI.
- [BandNews: fila para exames na rede municipal do Rio tem 1 milhão de pedidos](https://www.band.com.br/nacional/rj/fila-para-exames-na-rede-municipal-de-saude-do-rio-tem-1-milhao-de-pedidos)
- [BandNews: Sisreg após 1 milhão de pedidos na fila, Defensoria e MP cobram agilidade](https://www.band.com.br/nacional/rj/sisreg-apos-1-milhao-de-pedidos-na-fila-defensoria-e-mp-cobram-agilidade)
- [SBT News: fila por consultas no SUS de SP sobe 28% e chega a 1,65 milhão (auditoria do TCE-SP)](https://sbtnews.sbt.com.br/noticia/saude/fila-por-consultas-no-sus-de-sp-sobe-28-e-chega-a-1-65-mi)
- [Viva: fila do SUS em SP cresce 28,4% e 1 em cada 5 vagas é perdida, aponta TCE-SP](https://viva.com.br/cidadania-e-direitos/fila-do-sus-em-sp-cresce-284-e-1-em-cada-5-vagas-e-perdida-aponta-tce-sp.html)
- [Jornal Opção: projeto propõe prazos máximos de espera no SUS (PL 410/2026)](https://www.jornalopcao.com.br/saude/projeto-propoe-prazos-maximos-de-espera-para-consultas-exames-e-cirurgias-no-sus-794402/)
- [ND Mais: SUS amplia cirurgias, mas filas persistem (programa Agora Tem Especialistas)](https://ndmais.com.br/saude/sus-amplia-cirurgias-em-42-no-brasil-mas-filas-de-espera-ainda-deixam-pacientes-sem-atendimento/)

## Licença

[MIT](LICENSE)
