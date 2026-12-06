# Previsão de nota IMDb

Estimativa da nota IMDb de filmes e séries a partir de características conhecidas
da produção: tipo de título, ano, duração e gêneros. Projeto da disciplina
**Engenharia de Sistemas Inteligentes (CK0444)**, da Universidade Federal do Ceará.

O projeto cobre o ciclo completo de um sistema de aprendizado de máquina: dados,
modelos e serviço.

```
IMDb (datasets públicos) ─► pipeline de dados ─► pipeline de modelos ─► API + interface web
      TSV.gz                    CSV limpo         modelo .joblib        POST /predict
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

# 3. Treinar e salvar o modelo
python -m scripts.treinar_modelo_campeao

# 4. Subir a API e a interface
python -m uvicorn scripts.api_imdb:app --reload
```

Depois, abra <http://127.0.0.1:8000/> para a interface visual ou
<http://127.0.0.1:8000/docs> para a documentação interativa da API.

> Os dados (`data/raw/`, `data/processed/`) e o modelo (`models/*.joblib`) são
> gerados localmente e não são versionados no Git. A API só inicia depois que o
> modelo existe.

## Estrutura do projeto

```
.
├── scripts/
│   ├── preparar_dados_imdb.py       # baixa, filtra e junta os datasets do IMDb
│   ├── analisar_dados_imdb.py       # relatório exploratório da base processada
│   ├── avaliar_modelos.py           # compara baseline, Ridge e Random Forest
│   ├── treinar_modelo_campeao.py    # treina o modelo escolhido e salva o artefato
│   └── api_imdb.py                  # API FastAPI e entrega da interface web
├── static/
│   └── index.html                   # interface visual (tema escuro, sem dependências)
├── reports/
│   └── comparacao_modelos.csv       # métricas dos modelos candidatos
├── tests/                           # testes unitários de cada módulo
├── data/                            # (gerado) raw/ e processed/
├── models/                          # (gerado) modelo_imdb.joblib
└── requirements.txt
```

## 1. Pipeline de dados

Baixa os arquivos públicos `title.basics` e `title.ratings` do IMDb, combina os
títulos com suas notas e grava o resultado em `data/processed/imdb_titles.csv`.
O processamento é feito em blocos de 200 mil linhas para não carregar o arquivo
inteiro na memória, e a escrita é atômica (arquivo temporário seguido de
renomeação), de modo que uma falha não deixa uma base pela metade.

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

Depois da limpeza, a base tem **191.947 títulos**, sem ausências ou IDs
duplicados; a mediana de duração é 92 minutos, o percentil 95 é 142 e o máximo
é 600.

## 2. Pipeline de modelos

O experimento compara três candidatos sobre a mesma divisão de dados (80% treino
e 20% teste, semente fixa):

- **Baseline:** sempre prevê a média das notas. Serve de piso: qualquer modelo útil precisa superá-lo.
- **Regressão Ridge:** modelo linear regularizado.
- **Random Forest:** conjunto de árvores de decisão.

Gêneros são codificados individualmente (um título pode ter vários); tipo de
título usa codificação one-hot e as variáveis numéricas (ano e duração) são
padronizadas. Todo o pré-processamento fica dentro do `Pipeline` do scikit-learn,
ajustado só com os dados de treino. `numVotes`, identificador e título não entram
como características.

```bash
python -m scripts.avaliar_modelos
```

### Resultados

Execução sobre a base baixada em 06/12/2026. Para MAE e RMSE, menor é melhor; para
R², maior é melhor.

| Modelo | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| **Random Forest** | **0,7686** | **1,0229** | **0,3773** |
| Regressão Ridge | 0,8312 | 1,0898 | 0,2932 |
| Baseline (média) | 1,0211 | 1,2963 | 0,0000 |

A Random Forest reduz o erro médio absoluto em cerca de 25% em relação ao
baseline, ou seja, erra em média 0,77 ponto na escala de 1 a 10. Como o teste usa
uma divisão aleatória, esses números são uma referência inicial, não uma garantia
de desempenho em lançamentos futuros. A tabela completa está em
[`reports/comparacao_modelos.csv`](reports/comparacao_modelos.csv).

### Treino do modelo final

O modelo escolhido é ajustado com todos os títulos e salvo, junto com seu
pré-processamento, em `models/modelo_imdb.joblib`:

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
- exemplos prontos para os quatro tipos de título;
- resultado em medidor animado, com faixa da nota e estrelas;
- histórico das últimas estimativas, guardado no navegador, para refazer consultas com um clique;
- indicador de conexão com a API e layout adaptado a celulares.

### Endpoints

| Método | Rota | Descrição |
| --- | --- | --- |
| `GET` | `/` | Interface web. |
| `GET` | `/health` | Verifica se o serviço iniciou. |
| `GET` | `/genres` | Lista os gêneros reconhecidos pelo modelo. |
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

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"titleType": "movie", "startYear": 2026, "runtimeMinutes": 110, "genres": ["Drama", "Comedy"]}'
```

A resposta contém `estimatedRating` (nota estimada, com duas casas decimais) e
`ratingScale`. A API valida tipo, ano, duração e gêneros; gêneros desconhecidos
retornam erro 422 com a lista dos não reconhecidos. Se o modelo não existir, o
serviço informa o comando para treiná-lo.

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

- **Poucas características.** Só tipo, ano, duração e gêneros entram no modelo, e esses dados explicam cerca de 38% da variação das notas (R² de 0,3773). Elenco, direção, roteiro e sinopse influenciam muito a recepção de um título e não estão incluídos.
- **Viés de seleção.** O corte de 100 votos deixa de fora títulos pouco conhecidos.
- **Avaliação com divisão aleatória.** O teste mistura épocas diferentes; o desempenho em lançamentos futuros pode ser pior.
- **Dados de uma data específica.** O resultado muda conforme o download do IMDb.

## Próximos passos

Ideias de evolução, a serem implementadas em etapas e commits separados:

1. Incluir direção, roteiro e elenco (`title.crew`, `title.principals`) com
   características históricas calculadas exclusivamente a partir dos dados de
   treino, evitando vazamento.
2. Avaliar com validação cruzada e uma divisão temporal (treinar em títulos mais
   antigos e testar nos mais recentes), além de comparar `HistGradientBoostingRegressor`
   e ajustar hiperparâmetros, incluindo a Random Forest.
3. Explorar características adicionais: década, quantidade de gêneros, países,
   idiomas (`title.akas`), temporadas e episódios (`title.episode`).
4. Salvar métricas, data do treino e quantidade de títulos junto da versão do
   modelo; disponibilizar essas informações em `GET /model-info`.
5. Exibir uma faixa de incerteza e uma explicação das características que mais
   influenciaram cada estimativa.
6. Gerar gráficos da distribuição das notas, do erro por tipo de título e das
   notas previstas contra as reais.
