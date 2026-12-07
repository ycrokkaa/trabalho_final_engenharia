# Previsão de nota IMDb

Estimativa da nota IMDb de filmes e séries a partir de características disponíveis
da produção: tipo, ano, duração, gêneros, país/idioma de origem e histórico de
direção, roteiro e elenco. Projeto da disciplina
**Engenharia de Sistemas Inteligentes (CK0444)**, da Universidade Federal do Ceará.

O projeto cobre o ciclo completo de um sistema de aprendizado de máquina: dados,
modelos e serviço.

```
IMDb (datasets públicos) ─► pipeline de dados ─► avaliação temporal ─► modelo + API web
      TSV.gz                    CSV enriquecido     CV + holdout        nota e incerteza
```

## Sumário

- [Início rápido](#início-rápido)
- [Estrutura do projeto](#estrutura-do-projeto)
- [1. Pipeline de dados](#1-pipeline-de-dados)
- [2. Pipeline de modelos](#2-pipeline-de-modelos)
- [3. Módulo de serviço](#3-módulo-de-serviço)
- [Testes](#testes)
- [Limitações](#limitações)
- [Próximos passos](#próximos-passos)

## Início rápido

Recomendado: Python 3.10 ou superior. Execute os comandos na raiz do projeto, na ordem:

```bash
# 1. Dependências (recomendado: dentro de um ambiente virtual)
python -m venv .venv
source .venv/bin/activate        # Windows (PowerShell): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Baixar e preparar os dados
python -m scripts.preparar_dados_imdb

# 3. Avaliar os candidatos, gerar metricas e graficos
python -m scripts.avaliar_modelos

# 4. Treinar e salvar o modelo escolhido pela avaliacao temporal
python -m scripts.treinar_modelo_campeao

# 5. Subir a API e a interface
python -m uvicorn scripts.api_imdb:app --reload
```

Depois, abra <http://127.0.0.1:8000/> para a interface visual ou
<http://127.0.0.1:8000/docs> para a documentação interativa da API.

> Os dados (`data/raw/`, `data/processed/`) e o modelo (`models/*.joblib`) são
> gerados localmente e não são versionados no Git. A API só inicia depois que o
> modelo, os metadados e o cadastro reduzido de profissionais foram gerados.

## Estrutura do projeto

```
.
├── scripts/
│   ├── preparar_dados_imdb.py       # baixa, filtra e junta os datasets do IMDb
│   ├── analisar_dados_imdb.py       # relatório exploratório da base processada
│   ├── avaliar_modelos.py           # CV, holdouts e busca de hiperparâmetros
│   ├── model_features.py            # histórico de pessoas sem vazamento temporal
│   ├── gerar_graficos.py            # gráficos de distribuição e desempenho
│   ├── treinar_modelo_campeao.py    # treina o modelo escolhido e salva o artefato
│   └── api_imdb.py                  # API FastAPI e entrega da interface web
├── static/
│   └── index.html                   # interface visual (tema escuro, sem dependências)
├── reports/
│   ├── comparacao_modelos.csv       # métricas por modelo e estratégia de avaliação
│   ├── predicoes_temporais.csv      # previsões do holdout por título
│   └── figures/                     # gráficos para o relatório/apresentação
├── tests/                           # testes unitários de cada módulo
├── data/                            # (gerado) raw/ e processed/
├── models/                          # (gerados) modelo e metadados do treino
└── requirements.txt
```

## 1. Pipeline de dados

Baixa e combina os arquivos públicos `title.basics`, `title.ratings`,
`title.crew`, `title.principals`, `title.akas` e `name.basics`. O resultado
enriquecido fica em `data/processed/imdb_titles.csv`; um cadastro reduzido dos
profissionais usados pelo modelo fica em `data/processed/imdb_people.csv`.
Os quatro arquivos adicionais somam cerca de **1,73 GB comprimidos** no momento
da consulta. A primeira execução precisa de internet, espaço em disco e tempo
para baixar e processar esses arquivos. O processamento de títulos é feito em
blocos, e os arquivos de saída são substituídos atomicamente.

```bash
python -m scripts.preparar_dados_imdb                    # usa os arquivos já baixados
python -m scripts.preparar_dados_imdb --force-download   # baixa novamente
python -m scripts.preparar_dados_imdb --min-votes 500    # muda o corte de votos
```

### Critérios de seleção

| Critério | Motivo |
| --- | --- |
| Tipos `movie`, `tvMovie`, `tvSeries` e `tvMiniSeries` | Filmes, filmes para TV, séries e minisséries. |
| Título, ano, duração e ao menos um gênero preenchidos | São as características iniciais do modelo. |
| Duração entre 1 e 600 minutos | O limite de 10 horas remove valores extremos que distorceriam a escala da duração. |
| Sem títulos adultos | Fora do escopo do trabalho. |
| Pelo menos 100 votos | Reduz notas baseadas em poucas avaliações. Favorece títulos mais conhecidos, o que é uma limitação do conjunto. |

A nota (`averageRating`) é o alvo da previsão. `numVotes` é mantido apenas para
auditoria e **não** é usado como característica: essa informação não existe antes
do lançamento, então usá-la seria vazamento de dados. Orçamento não faz parte do
escopo atual.

O IMDb atualiza os arquivos regularmente, portanto o conjunto gerado depende da
data do download. Consulte os termos de uso dos datasets do IMDb antes de
redistribuir os dados.

### Análise exploratória

```bash
python -m scripts.analisar_dados_imdb
```

Na execução analisada em 06/12/2026, a base antes do filtro de duração continha
192.047 títulos, sem valores ausentes ou IDs duplicados. Foram identificados 100
registros acima de 600 minutos, incluindo um valor extremo de 3.692.080 minutos.
O pipeline exclui esses registros da base de modelagem.

Depois da limpeza, a base inicial tinha **191.947 títulos**, sem ausências ou
IDs duplicados; a mediana de duração era 92 minutos, o percentil 95 era 142 e
o máximo era 600. O número pode mudar conforme a versão dos datasets baixada.

### Características derivadas

- Década e quantidade de gêneros, derivadas do ano e dos gêneros.
- País e idioma da entrada original em `title.akas`; entradas de títulos
  alternativos não originais são descartadas para reduzir a inclusão de
  localizações adicionadas após o lançamento.
- IDs de diretores e roteiristas de `title.crew` e até dez atores/atrizes
  principais de `title.principals`.
- O arquivo reduzido de nomes é filtrado de `name.basics`; a API usa esses nomes
  para busca e envia os IDs IMDb ao modelo.

Temporadas e episódios **não são usados**: esses totais só ficam completos após
o lançamento da série e seriam informação futura para a previsão pretendida.

## 2. Pipeline de modelos

O experimento combina validação cruzada e duas divisões de teste. Para controlar
o custo de processamento, os holdouts usam uma amostra determinística de até
50.000 títulos; a validação cruzada de 3 folds usa até 20.000 títulos dessa
amostra:

- **Baseline:** sempre prevê a média das notas. Serve de piso: qualquer modelo útil precisa superá-lo.
- **Regressão Ridge:** modelo linear regularizado.
- **Random Forest fixa:** 100 árvores, profundidade 20 e mínimo de 5 títulos por folha.
- **HistGradientBoosting:** boosting de árvores para comparação.
- **Random Forest ajustada:** busca em grade para profundidade e tamanho mínimo da folha; a busca usa validação cruzada no conjunto de treino.

O holdout temporal treina nos anos anteriores e testa nos anos mais recentes.
Cada linha de resultado identifica a estratégia de avaliação e o ano de corte.
O relatório também salva as previsões desse teste em
`reports/predicoes_temporais.csv`.

O modelo usa década, contagem de gêneros, país/idioma da entrada original,
tipo, ano e duração. Para direção, roteiro e elenco, um transformador histórico
calcula a média das notas de títulos de **anos estritamente anteriores** e apenas
dentro do conjunto de treino de cada fold/holdout. Assim, nem a nota do próprio
título nem as notas do mesmo ano entram nesses valores. `numVotes`, identificador
e título não são características.

```bash
python -m scripts.avaliar_modelos
```

O comando grava as métricas, as previsões temporais e os gráficos em
`reports/figures/`: distribuição de notas, erro absoluto por tipo de título e
notas previstas contra as reais. A tabela de erro por tipo fica em
`reports/erro_por_tipo_titulo.csv`.

### Resultados

Execução sobre os dados IMDb baixados em 06/12/2026: holdout com amostra
determinística de 50.000 títulos, validação cruzada de 3 folds com 20.000 títulos
e corte temporal no ano de **2003** (treino anterior ao corte; teste a partir do
corte). Para MAE/RMSE, menor é melhor; para R², maior é melhor.

| Modelo | MAE CV | MAE aleatório | MAE temporal | RMSE temporal | R² temporal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline (média) | 1,0148 | 1,0149 | 1,0795 | 1,3859 | -0,0202 |
| Regressão Ridge | 0,7746 | 0,7578 | 0,8541 | 1,1209 | 0,3326 |
| Random Forest (20/5) | 0,7311 | 0,6996 | 0,8339 | 1,1049 | 0,3516 |
| **HistGradientBoosting** | **0,7146** | **0,6900** | **0,8174** | **1,1000** | **0,3573** |
| Random Forest (busca: 20/3) | 0,7278 | 0,6988 | 0,8326 | 1,1048 | 0,3517 |

O HistGradientBoosting obteve a menor MAE temporal nesta execução. A API usa a
Random Forest ajustada (profundidade 20, mínimo de 3 títulos por folha) para
fornecer também a dispersão entre árvores solicitada como faixa aproximada de
incerteza. A diferença entre modelos é uma comparação experimental, não uma
garantia de desempenho em novos lançamentos. A tabela completa, incluindo
RMSE/R² dos outros cenários, está em
[`reports/comparacao_modelos.csv`](reports/comparacao_modelos.csv).

### Treino do modelo final

O modelo Random Forest com menor MAE temporal entre as candidatas Random Forest
é ajustado com todos os títulos e salvo, junto com seu pré-processamento, em
`models/modelo_imdb.joblib`. Se a avaliação ainda não foi executada, o treino
usa como fallback os parâmetros configurados (profundidade 20, mínimo de 5 por
folha). Os metadados são salvos em
`models/modelo_imdb.metadata.json`:

```bash
python -m scripts.treinar_modelo_campeao
```

O arquivo `.joblib` é ignorado pelo Git; execute o comando novamente para
recriá-lo antes de iniciar o serviço.

## 3. Módulo de serviço

```bash
python -m uvicorn scripts.api_imdb:app --reload
```

### Interface web

Em <http://127.0.0.1:8000/> há uma interface em português, com tema escuro, que
permite usar o modelo sem escrever JSON:

- campos de tipo, ano e duração, com controles deslizantes sincronizados;
- busca e seleção de até cinco gêneros, mostrados como etiquetas removíveis;
- seleção de países/idiomas da entrada original e busca de profissionais pelo nome;
- exemplos prontos para os quatro tipos de título;
- resultado em medidor animado, com faixa de incerteza aproximada, explicações e estrelas;
- histórico das últimas estimativas, guardado no navegador, para refazer consultas com um clique;
- versão do modelo, data de treinamento, número de títulos e métricas temporais;
- indicador de conexão com a API e layout adaptado a celulares.

### Endpoints

| Método | Rota | Descrição |
| --- | --- | --- |
| `GET` | `/` | Interface web. |
| `GET` | `/health` | Verifica se o serviço iniciou. |
| `GET` | `/genres` | Lista os gêneros reconhecidos pelo modelo. |
| `GET` | `/feature-options` | Lista países e idiomas aceitos pelo modelo. |
| `GET` | `/people?q=nome` | Busca profissionais; exige pelo menos duas letras. |
| `GET` | `/model-info` | Versão, data, quantidade de dados e métricas de validação. |
| `POST` | `/predict` | Estima a nota de um título. |
| `GET` | `/docs` | Documentação interativa (Swagger). |

### Exemplo de uso

Campos de `POST /predict`:

| Campo | Regra |
| --- | --- |
| `titleType` | `movie`, `tvMovie`, `tvSeries` ou `tvMiniSeries` |
| `startYear` | inteiro de 1888 a 2100 |
| `runtimeMinutes` | inteiro de 1 a 600 |
| `genres` | de 1 a 5 gêneros reconhecidos pelo modelo (consulte `/genres`) |
| `countries`, `languages` | listas opcionais de até 5 códigos (consulte `/feature-options`) |
| `directors`, `writers`, `cast` | listas opcionais de IDs IMDb obtidos em `/people` |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"titleType":"movie","startYear":2026,"runtimeMinutes":110,"genres":["Drama","Comedy"],"countries":["us"],"languages":["en"],"directors":[],"writers":[],"cast":[]}'
```

A resposta contém `estimatedRating`, `lowerBound`, `upperBound`, `ratingScale` e
`explanations`. A faixa usa os percentis 10 e 90 das previsões individuais das
árvores: é uma medida aproximada de dispersão, **não um intervalo calibrado**.
As explicações são comparações locais com valores de referência, não atribuições
causais. Opções desconhecidas retornam erro 422. Se modelo, metadados ou cadastro
de pessoas estiverem ausentes, o serviço informa o comando para recriá-los.

A nota retornada é uma estimativa experimental, não uma nota oficial nem garantia
do resultado de um título.

## Testes

```bash
python -m unittest discover -s tests -v
```

Há testes para cada módulo: limpeza e junção dos dados, relatório exploratório,
comparação de modelos, treino e salvamento do artefato, e a API (saúde, gêneros,
página inicial e validação de entradas).

## Limitações

- **Viés de seleção.** O corte de 100 votos deixa de fora títulos pouco conhecidos e títulos sem avaliações suficientes.
- **Novos profissionais.** Diretores, roteiristas e elenco sem histórico recebem valores de referência; o desempenho para equipes inéditas pode ser inferior.
- **Faixa aproximada.** A dispersão entre árvores não é um intervalo de confiança calibrado nem uma garantia de que a nota real ficará dentro da faixa.
- **Explicações locais.** As comparações ajudam a interpretar uma estimativa, mas não demonstram relações causais.
- **Disponibilidade temporal.** O modelo usa o país e idioma marcados como originais no dataset IMDb; isso reduz, mas não prova, que a informação estava disponível exatamente na data de lançamento.
- **Atualização dos dados.** O dataset IMDb é atualizado regularmente; resultados e tamanho da base mudam conforme a data do download.

## Próximos passos

Melhorias futuras possíveis incluem calibrar a faixa de incerteza, avaliar
periodicamente em novos períodos e investigar dados adicionais que estejam
disponíveis antes do lançamento e tenham cobertura consistente.
