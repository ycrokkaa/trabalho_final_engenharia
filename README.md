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

Este guia é para Windows e pressupõe que você nunca instalou Python nem executou
um projeto. Siga os passos na ordem. A primeira preparação baixa arquivos
grandes do IMDb e pode demorar.

### 1. Instale o Python

1. Abra a página oficial de downloads do [Python para Windows](https://www.python.org/downloads/windows/).
2. Escolha **Python 3.13 ou mais recente** e baixe o instalador
   **Windows installer (64-bit)**. O projeto foi testado com Python 3.13;
   versões mais novas podem ser usadas para criar o ambiente, mas ainda não
   foram validadas pelo projeto.
3. Execute o instalador. Na primeira tela, marque **Add python.exe to PATH** e
   clique em **Install Now**.
4. Quando a instalação terminar, feche e abra novamente o PowerShell. Para abrir,
   procure **PowerShell** no menu Iniciar.
5. Confira a instalação digitando:

   ```powershell
   py --version
   ```

   Deve aparecer `Python 3.13.x` ou uma versão mais nova, como `Python 3.14.x`.
   Se aparecer que `py` não foi encontrado, feche e abra o PowerShell novamente.
   Se continuar, reinstale o Python e confirme que marcou **Add python.exe to
   PATH**.

### 2. Baixe os arquivos do projeto

1. Abra o [repositório do projeto no GitHub](https://github.com/ycrokkaa/trabalho_final_engenharia).
2. Clique no botão verde **Code** e depois em **Download ZIP**.
3. Abra a pasta de Downloads e extraia o arquivo ZIP. Não execute os comandos
   dentro do ZIP: use a pasta extraída.
4. Abra a pasta extraída. Clique com o botão direito em uma área vazia e escolha
   **Open in Terminal** ou **Abrir no Terminal**. Se essa opção não aparecer,
   abra o PowerShell e entre na pasta extraída. Por exemplo, se ela estiver em
   Downloads:

   ```powershell
   cd "$HOME\Downloads\trabalho_final_engenharia-main"
   ```

   Se você extraiu em outro lugar, troque o caminho pelo local escolhido.
5. Confirme que está na pasta certa:

   ```powershell
   Get-ChildItem
   ```

   A lista deve incluir `requirements.txt`, `scripts` e `static`.

### 3. Instale as bibliotecas do projeto

No terminal aberto dentro da pasta do projeto, execute estes comandos **um de
cada vez, na ordem abaixo**. Espere cada comando terminar antes de executar o
próximo:

```powershell
py -m venv .venv
```

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
python --version
```

```powershell
python -m pip install -r requirements.txt
```

O primeiro comando cria um ambiente isolado usando a versão padrão do Python
instalada no computador. O segundo ativa esse ambiente; `(.venv)` deve aparecer
no início da linha do terminal. O terceiro confere a versão ativa: ela deve ser
**3.13 ou mais recente**. O projeto foi testado com Python 3.13; usar uma versão
mais nova não garante que todas as bibliotecas e funções já sejam compatíveis.
O quarto comando instala as bibliotecas necessárias; espere até ele terminar.

Se o PowerShell bloquear a ativação do ambiente, execute este comando **na mesma
janela** e tente ativar novamente:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Depois, ative o ambiente:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Escolha entre o modo rápido e o completo

Há dois caminhos. Para apenas testar o projeto primeiro, escolha **Rápido**.
Para gerar os relatórios e usar mais informações, escolha **Completo**.

| | Rápido | Completo |
| --- | --- | --- |
| Download inicial | Cerca de 240 MB comprimidos: títulos e notas | Cerca de 1,96 GB comprimidos: os arquivos básicos e os de elenco, equipe, países e idiomas |
| Informações usadas | Tipo, ano, duração e gêneros | As informações do modo rápido, mais país/idioma e histórico de direção, roteiro e elenco |
| Treino | Até 30 mil títulos e 25 árvores | Todos os títulos preparados e 100 árvores |
| Correspondência exata com um título conhecido | Não: faltam elenco, equipe, países e idiomas | Sim, se todos os recursos coincidirem com um único registro |
| Tempo e precisão | Mais rápido, com possível perda de precisão e sem avaliação completa | Mais demorado e abrangente; permite comparar modelos e medir o desempenho |
| Relatórios/gráficos | Não são gerados | Gerados pela avaliação |

O tamanho dos arquivos pode mudar quando o IMDb atualiza seus datasets. O modo
completo levou cerca de **33 minutos para treinar** nesta máquina, além do tempo
de download, preparação e avaliação. O modo rápido usa menos arquivos e uma
amostra menor para reduzir a espera; o tempo real depende do computador.

**Recomendado para começar: modo Rápido.** No terminal, execute:

```powershell
python -m scripts.preparar_dados_imdb --perfil rapido
python -m scripts.treinar_modelo_campeao --rapido
```

O primeiro comando baixa e prepara apenas os arquivos de títulos e notas. O
segundo treina o modelo com até 30 mil títulos. Você pode pular a comparação de
modelos e os gráficos nesse caminho.

**Para usar o modo Completo**, execute estes comandos, nesta ordem:

```powershell
python -m scripts.preparar_dados_imdb --perfil completo
python -m scripts.avaliar_modelos
python -m scripts.treinar_modelo_campeao
```

O primeiro comando baixa também os arquivos extras. O segundo compara os
modelos e gera os gráficos; o terceiro treina o modelo completo. Os arquivos já
baixados são reutilizados quando você muda do modo rápido para o completo.

> **Já tem os dados e o modelo?** Se os arquivos de dados e
> `models/modelo_imdb.joblib` já existem para o modo que você escolheu, pule os
> comandos de preparação/treino (e avaliação, se escolheu o completo) e inicie
> diretamente o passo 5.
>
> Os dados e o modelo são criados localmente e não vêm no ZIP do GitHub. Por isso,
> uma instalação nova precisa executar os comandos do modo escolhido.

Se quiser mudar de Rápido para Completo mais tarde, execute os três comandos do
modo completo acima e reinicie o servidor da API. Os dois modos usam o mesmo
caminho para salvar o modelo; o modelo completo substitui o rápido quando você
o treina.

### 5. Inicie o site e a API

```powershell
python -m uvicorn scripts.api_imdb:app --host 127.0.0.1 --port 8081
```

Deixe esse terminal aberto. Quando aparecer a mensagem de que o servidor está
rodando, abra no navegador:

- [Interface para fazer previsões](http://127.0.0.1:8081/)
- [Documentação interativa da API](http://127.0.0.1:8081/docs)

Na interface, preencha os campos e clique em **Estimar nota**. Para testar pela
documentação, abra `POST /predict`, clique em **Try it out**, cole o exemplo
abaixo e clique em **Execute**:

```json
{
  "titleType": "movie",
  "startYear": 2026,
  "runtimeMinutes": 110,
  "genres": ["drama"],
  "countries": [],
  "languages": [],
  "directors": [],
  "writers": [],
  "cast": []
}
```

No modo rápido, mantenha países, idiomas e profissionais como listas vazias,
pois esses dados não foram baixados. No modo completo, você pode preencher
opções que a API disponibilizar. Para encerrar o servidor, volte ao terminal e
pressione **Ctrl+C**.

### Se algo der errado

- **`python` ou `py` não foi encontrado:** feche e abra o terminal novamente.
  Se continuar, reinstale o Python marcando **Add python.exe to PATH**.
- **Erro de ativação do `.venv`:** use o comando `Set-ExecutionPolicy` do passo 3.
- **`WinError 10013` ao iniciar o servidor:** tente trocar a porta para `8765` no
  comando e abra o endereço correspondente, por exemplo
  <http://127.0.0.1:8765/>.
- **Erro dizendo que o modelo ou os dados não existem:** execute os comandos de
 preparação e treino do modo escolhido e tente iniciar a API novamente.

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

No modo completo, baixa e combina os arquivos públicos `title.basics`,
`title.ratings`, `title.crew`, `title.principals`, `title.akas` e `name.basics`.
No modo rápido, baixa apenas `title.basics` e `title.ratings`. O resultado fica
em `data/processed/imdb_titles.csv`; no modo rápido, o cadastro de profissionais
em `data/processed/imdb_people.csv` fica vazio.
Os quatro arquivos adicionais somam cerca de **1,73 GB comprimidos** no momento
da consulta. A primeira execução precisa de internet, espaço em disco e tempo
para baixar e processar esses arquivos. O processamento de títulos é feito em
blocos, e os arquivos de saída são substituídos atomicamente.
Quando um título não tem país ou idioma disponível, o projeto grava um marcador
interno de dado ausente. Isso evita que colunas sem valores causem erro no
treinamento; não use o texto `"unknown"` como substituto, pois ele seria tratado
como se fosse uma categoria real do IMDb.

```bash
python -m scripts.preparar_dados_imdb                    # usa os arquivos já baixados
python -m scripts.preparar_dados_imdb --force-download   # baixa novamente
python -m scripts.preparar_dados_imdb --min-votes 500    # muda o corte de votos
python -m scripts.preparar_dados_imdb --perfil rapido    # prepara só títulos e notas
```

O perfil padrão é `completo`. Se preparar os dados no modo rápido e depois
quiser usar o completo, execute `python -m scripts.preparar_dados_imdb --perfil
completo`; os dois arquivos básicos baixados antes serão reutilizados.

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

Essa avaliação pertence ao caminho completo. No modo rápido, o modelo é treinado
diretamente, sem validação cruzada, busca de parâmetros ou gráficos.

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

Para treinar mais rápido, use:

```bash
python -m scripts.treinar_modelo_campeao --rapido
```

Esse modo seleciona uma amostra determinística de até **30.000 títulos** e usa
**25 árvores**. Ele registra `validationMetrics: null`, pois não executa a
avaliação completa. O modo completo continua sendo o padrão: usa todos os
títulos disponíveis e 100 árvores. Se os dados foram preparados no modo rápido,
o treino rápido é necessário; para treinar o completo, prepare os dados com
`--perfil completo`, execute a avaliação e treine sem `--rapido`.

## 3. Módulo de serviço

```bash
python -m uvicorn scripts.api_imdb:app --reload
```

### Interface web

Em <http://127.0.0.1:8000/> há uma interface em português, com tema escuro, que
permite usar o modelo sem escrever JSON:

- campos de tipo, ano e duração, com controles deslizantes sincronizados;
- busca e seleção de até cinco gêneros, mostrados como etiquetas removíveis;
- seleção dos países, idiomas e profissionais registrados para o título;
- correspondência exata com a nota registrada quando todos os recursos identificam um único registro;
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
| `GET` | `/feature-options` | Lista países e idiomas encontrados nos dados preparados. |
| `GET` | `/people?q=nome` | Busca profissionais; exige pelo menos duas letras. |
| `GET` | `/model-info` | Versão, data, quantidade de dados e métricas de validação. |
| `POST` | `/predict` | Retorna uma correspondência exata única ou estima a nota do título. |
| `GET` | `/docs` | Documentação interativa (Swagger). |

### Exemplo de uso

Campos de `POST /predict`:

| Campo | Regra |
| --- | --- |
| `titleType` | `movie`, `tvMovie`, `tvSeries` ou `tvMiniSeries` |
| `startYear` | inteiro de 1888 a 2100 |
| `runtimeMinutes` | inteiro de 1 a 600 |
| `genres` | de 1 a 5 gêneros reconhecidos pelo modelo (consulte `/genres`) |
| `countries`, `languages` | listas opcionais de até 100 códigos (consulte `/feature-options`) |
| `directors`, `writers`, `cast` | listas opcionais de até 100 IDs IMDb obtidos em `/people` |

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"titleType":"movie","startYear":2026,"runtimeMinutes":110,"genres":["Drama","Comedy"],"countries":["us"],"languages":["en"],"directors":[],"writers":[],"cast":[]}'
```

A resposta inclui `resultType`. Se os dados coincidirem com exatamente um
registro, `resultType` será `exact_match` e `estimatedRating` será a nota
armazenada nesse registro. Se não houver correspondência única, será
`model_estimate`, com `lowerBound`, `upperBound` e `explanations`. A faixa usa os
percentis 10 e 90 das previsões individuais das árvores; é aproximada, **não um
intervalo calibrado**. Países e idiomas presentes no dataset, mas não
reconhecidos pelo modelo, são ignorados na estimativa e listados em
`ignoredOptions`. Gêneros ou profissionais desconhecidos retornam erro 422.

A correspondência exata usa o conjunto de características do modelo, não o nome
do filme: tipo, ano, duração, gêneros, países, idiomas, direção, roteiro e
elenco. Se duas ou mais produções tiverem a mesma combinação, o sistema não
escolhe uma nota arbitrariamente e usa a estimativa do modelo. No modo rápido,
os dados de elenco, equipe, países e idiomas não estão disponíveis, então o
sistema sempre estima. A nota de uma correspondência exata é a do snapshot IMDb
baixado pelo projeto e pode estar desatualizada em relação ao IMDb atual.
O campo de elenco corresponde aos até dez atores ou atrizes principais que o
pipeline extrai do dataset, não necessariamente ao elenco completo exibido no
IMDb.

A estimativa é experimental, não uma nota oficial nem garantia do resultado de
um título.

## Testes

```bash
python -m unittest discover -s tests -v
```

Há testes para cada módulo: limpeza e junção dos dados, relatório exploratório,
comparação de modelos, treino e salvamento do artefato, e a API (saúde, gêneros,
página inicial, correspondência exata por características e validação de entradas).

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
