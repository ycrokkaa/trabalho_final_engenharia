# Previsao de nota IMDb

Projeto da disciplina Engenharia de Sistemas Inteligentes (CK0444), da
Universidade Federal do Ceara. O objetivo e estimar a nota IMDb de filmes e
series a partir de caracteristicas conhecidas da producao.

## Requisitos do trabalho

O projeto sera desenvolvido em tres modulos:

1. **Pipeline de dados:** extrair, limpar, tratar e carregar os dados, explicando
   os criterios de selecao.
2. **Pipeline de modelos:** experimentar metodos candidatos, avaliar os
   resultados, treinar o modelo escolhido e salvar o artefato.
3. **Modulo de servico:** disponibilizar o modelo por uma API e demonstrar seu
   funcionamento.

## Etapa atual: pipeline de dados

Esta primeira funcionalidade baixa os arquivos publicos `title.basics` e
`title.ratings` do IMDb, combina os titulos com suas notas e grava um CSV
processado em `data/processed/imdb_titles.csv`.

### Criterios de selecao

- Inclui filmes, filmes para TV, series e miniseries.
- Exige titulo, ano, duracao e pelo menos um genero, pois essas informacoes
  serao usadas como caracteristicas iniciais do modelo.
- Mantem duracoes entre 1 e 600 minutos. O limite de 10 horas remove valores
  extremos que distorceriam a escala da caracteristica de duracao.
- Exclui titulos adultos.
- Exige pelo menos 100 votos para reduzir notas baseadas em poucas avaliacoes.
  Esse limite favorece titulos mais conhecidos e sera considerado uma limitacao
  do conjunto.
- A nota (`averageRating`) e o alvo da previsao; `numVotes` e mantido para
  auditoria, mas nao deve ser usado como caracteristica do modelo, pois nao e
  uma informacao disponivel para uma previsao antes do lancamento.
- Orcamento nao faz parte do escopo atual.

O IMDb atualiza os arquivos regularmente. O conjunto gerado depende da data do
download. Consulte os termos de uso dos datasets do IMDb antes de redistribuir
os dados.

### Executar

```powershell
python -m pip install -r requirements.txt
python scripts/preparar_dados_imdb.py
```

Os arquivos de origem ficam em `data/raw/` e o resultado em `data/processed/`;
esses dados nao sao versionados no Git. Para baixar novamente os arquivos de
origem:

```powershell
python scripts/preparar_dados_imdb.py --force-download
```

### Analise exploratoria inicial

Depois de gerar a base, execute:

```powershell
python scripts/analisar_dados_imdb.py
```

Na execucao analisada em 06/12/2026, a base antes do filtro de duracao continha
192.047 titulos, sem valores ausentes ou IDs duplicados. Foram identificados
100 registros acima de 600 minutos, incluindo um valor extremo de 3.692.080
minutos. O pipeline exclui esses registros da base de modelagem; a analise
exploratoria executada depois da limpeza mostra os valores efetivamente usados.
Apos a limpeza, a base tem 191.947 titulos, sem ausencias ou IDs duplicados; a
mediana de duracao e 92 minutos, o percentil 95 e 142 e o maximo e 600.

### Testes

```powershell
python -m unittest discover -s tests -v
```

## Modulo de pipeline de modelos

O experimento inicial compara um baseline que sempre prediz a media das notas,
uma regressao Ridge e uma Random Forest. Os dados sao divididos em treino e
teste (80%/20%, semente fixa). Generos sao codificados individualmente; tipo de
titulo e variaveis numericas sao tratados no pipeline. `numVotes`, identificador
e titulo nao sao usados como entradas. MAE e RMSE menores e R2 maior indicam
melhores resultados.

Na execucao da base baixada em 06/12/2026, a Random Forest foi a melhor entre os
candidatos: MAE 0,7686, RMSE 1,0229 e R2 0,3773. Como o teste usa uma divisao
aleatoria, esses resultados sao uma referencia inicial, nao uma garantia de
desempenho em lancamentos futuros. A tabela completa esta em
`reports/comparacao_modelos.csv`.

```powershell
python scripts/avaliar_modelos.py
```

Apos comparar os candidatos, o modelo escolhido pode ser ajustado com todos os
titulos e salvo com seu pre-processamento em `models/modelo_imdb.joblib`:

```powershell
python -m scripts.treinar_modelo_campeao
```

O arquivo `.joblib` e gerado localmente e ignorado pelo Git; execute novamente
esse comando para recria-lo antes de iniciar o servico.

## Modulo de servico

Com o modelo treinado, inicie a API:

```powershell
python -m uvicorn scripts.api_imdb:app --reload
```

Abra `http://127.0.0.1:8000/` para usar a interface visual em portugues. Ela
permite preencher os dados, pesquisar e selecionar ate cinco generos, escolher
exemplos para os quatro tipos de titulo e ver o resultado sem escrever JSON.
Os generos sao carregados de `GET /genres`.

A interface envia os dados ao endpoint `POST /predict`. Os campos aceitos sao
tipo de titulo (`movie`, `tvMovie`, `tvSeries` ou `tvMiniSeries`), ano de 1888
a 2100, duracao de 1 a 600 minutos e de 1 a 5 generos reconhecidos pelo modelo.
Para testar a API diretamente ou consultar o esquema completo, abra
`http://127.0.0.1:8000/docs`. Exemplo de requisicao:

```json
{
  "titleType": "movie",
  "startYear": 2026,
  "runtimeMinutes": 110,
  "genres": ["Drama", "Comedy"]
}
```

`GET /health` verifica se o servico iniciou. A API valida tipo, ano, duracao e
generos; se o modelo nao existir, informa o comando para treina-lo. A nota
retornada e uma estimativa experimental, nao uma nota oficial ou garantia.
