"""
VezCerta - preparação dos dados e treino do modelo de faltas.

Roda no seu computador, UMA vez (ou sempre que os dados mudarem).
Lê os arquivos de agendamentos (por padrão, a base FICTÍCIA em db_ficticio/,
gerada por gerar_dados_ficticios.py) e gera arquivos pequenos que o painel
(HostGator) e a API (Render) usam:

    api/dados/indicadores.json      números gerais
    api/dados/faltas.json           faltas por especialidade, idade, risco...
    api/dados/evolucao.json         série mensal de agendamentos e faltas
    api/dados/fila.json             fila de prioridade (sem identificadores)
    api/dados/modelo_faltas.json    modelo de previsão de falta (coeficientes)
    dashboard/dados.js              os mesmos dados, para o dashboard estático

Uso:
    python preparacao/gerar_dados_ficticios.py
    python preparacao/preparar_dados.py            # usa db_ficticio/
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
SAIDA_API = RAIZ / "api" / "dados"
SAIDA_DASH = RAIZ / "dashboard"

# Prazo máximo de espera por risco (dias). Azul não tinha prazo no projeto
# original: adotamos 365 dias como hipótese para "eletivo".
LIMITE_DIAS = {"VERMELHO": 30, "AMARELO": 90, "VERDE": 180, "AZUL": 365}
ORDEM_RISCO = ["VERMELHO", "AMARELO", "VERDE", "AZUL"]
ORDEM_FAIXA = ["0-14", "15-29", "30-44", "45-59", "60-74", "75+"]
TOP_ESPECIALIDADES = 25
AMOSTRA_TREINO = 600_000
SEMENTE = 42

CATEGORICAS = ["especialidade", "procedimento_tipo", "risco", "faixa_etaria", "sexo", "tipo_vaga"]
NUMERICAS = ["hist_agendamentos_log", "hist_taxa_falta", "hist_primeira_vez"]
ROTULOS = {
    "especialidade": "Especialidade",
    "procedimento_tipo": "Tipo de procedimento",
    "risco": "Classificação de risco",
    "faixa_etaria": "Faixa etária",
    "sexo": "Sexo",
    "tipo_vaga": "Tipo de vaga",
    "hist_agendamentos_log": "Nº de agendamentos anteriores",
    "hist_taxa_falta": "Taxa de faltas anteriores",
    "hist_primeira_vez": "Primeiro agendamento no sistema",
}


def salvar_json(nome, obj):
    caminho = SAIDA_API / nome
    caminho.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"  -> {caminho.relative_to(RAIZ)} ({caminho.stat().st_size / 1024:.0f} KB)")


def carregar(db: Path):
    print("1/6 Carregando dados brutos...")
    s = pl.scan_parquet(str(db / "solicitacao-*.parquet"))
    proc = (
        pl.read_parquet(str(db / "procedimento-*.parquet"))
        .with_columns(pl.col("procedimento_sisreg_id").cast(pl.Utf8))
        .unique("procedimento_sisreg_id")
        .select("procedimento_sisreg_id", "procedimento", "procedimento_tipo", "procedimento_especialidade")
    )
    df = (
        s.select(
            "paciente_id", "paciente_sexo", "paciente_faixa_etaria", "data_solicitacao",
            "data_atualizacao", "solicitacao_status", "solicitacao_risco",
            pl.col("procedimento_sisreg_id").cast(pl.Utf8), "vaga_solicitada_tp",
        )
        .collect()
        .join(proc, on="procedimento_sisreg_id", how="left")
        .with_columns(
            pl.col("procedimento_especialidade").fill_null("SEM INFORMAÇÃO").alias("especialidade_full"),
            pl.col("procedimento_tipo").fill_null("SEM INFORMAÇÃO"),
            pl.col("solicitacao_risco").fill_null("AZUL").alias("risco"),
            pl.col("paciente_faixa_etaria").fill_null("SEM INFORMAÇÃO").alias("faixa_etaria"),
            pl.col("paciente_sexo").fill_null("SEM INFORMAÇÃO").alias("sexo"),
            pl.when(pl.col("vaga_solicitada_tp") == "1 VEZ").then(pl.lit("PRIMEIRA VEZ"))
            .otherwise(pl.lit("RETORNO")).alias("tipo_vaga"),
            pl.col("solicitacao_status").str.contains("FALTA").alias("faltou"),
            pl.col("solicitacao_status").str.contains("CONFIRMADO|FALTA").alias("com_desfecho"),
        )
    )
    top = (
        df.filter("com_desfecho").group_by("especialidade_full").len()
        .sort("len", descending=True).head(TOP_ESPECIALIDADES)["especialidade_full"].to_list()
    )
    df = df.with_columns(
        pl.when(pl.col("especialidade_full").is_in(top)).then(pl.col("especialidade_full"))
        .otherwise(pl.lit("OUTRAS")).alias("especialidade")
    )
    print(f"  {len(df):,} solicitações carregadas")
    return df


def indicadores(df):
    print("2/6 Calculando indicadores...")
    extracao = df["data_atualizacao"].max()
    desf = df.filter("com_desfecho")
    n_faltas = int(desf["faltou"].sum())
    anos = df.group_by(pl.col("data_solicitacao").dt.year().alias("ano")).len().sort("ano")
    por_ano = {int(a): int(n) for a, n in anos.iter_rows()}
    periodo_anos = (df["data_solicitacao"].max() - df["data_solicitacao"].min()).days / 365.25
    ind = {
        "periodo_inicio": df["data_solicitacao"].min().date().isoformat(),
        "periodo_fim": df["data_solicitacao"].max().date().isoformat(),
        "data_extracao": extracao.date().isoformat(),
        "total_solicitacoes": len(df),
        "total_pacientes": int(df["paciente_id"].drop_nulls().n_unique()),
        "agendamentos_com_desfecho": len(desf),
        "faltas": n_faltas,
        "taxa_falta_pct": round(100 * n_faltas / len(desf), 1),
        "faltas_por_ano": round(n_faltas / periodo_anos),
        "atendimentos_recuperaveis_ano_25pct": round(0.25 * n_faltas / periodo_anos),
        "pct_risco_azul": round(100 * (df["risco"] == "AZUL").mean(), 1),
        "pct_risco_vermelho": round(100 * (df["risco"] == "VERMELHO").mean(), 1),
        "agendamentos_sem_confirmacao": int(df["solicitacao_status"].str.contains("PENDENTE CONFIRMA").sum()),
        "solicitacoes_por_ano": por_ano,
        "limites_dias_por_risco": LIMITE_DIAS,
    }
    return ind, extracao


def tabelas_faltas(df):
    print("3/6 Tabelas de faltas e evolução...")
    desf = df.filter("com_desfecho")

    def por(col, ordem=None, top=None):
        t = (
            desf.group_by(col)
            .agg(pl.len().alias("agendamentos"), pl.col("faltou").sum().alias("faltas"))
            .with_columns((100 * pl.col("faltas") / pl.col("agendamentos")).round(1).alias("taxa_falta_pct"))
            .rename({col: "categoria"})
        )
        if ordem:
            t = t.with_columns(pl.col("categoria").replace_strict(
                {c: i for i, c in enumerate(ordem)}, default=99).alias("_o")).sort("_o").drop("_o")
        else:
            t = t.sort("agendamentos", descending=True)
        if top:
            t = t.head(top)
        return t.to_dicts()

    faltas = {
        "por_especialidade": por("especialidade_full", top=20),
        "por_faixa_etaria": por("faixa_etaria", ordem=ORDEM_FAIXA),
        "por_risco": por("risco", ordem=ORDEM_RISCO),
        "por_tipo_vaga": por("tipo_vaga"),
        "por_sexo": por("sexo"),
    }
    evol = (
        df.with_columns(pl.col("data_solicitacao").dt.strftime("%Y-%m").alias("mes"))
        .group_by("mes")
        .agg(
            pl.len().alias("solicitacoes"),
            pl.col("com_desfecho").sum().alias("agendamentos_com_desfecho"),
            pl.col("faltou").sum().alias("faltas"),
        )
        .with_columns((100 * pl.col("faltas") / pl.col("agendamentos_com_desfecho")).round(1).alias("taxa_falta_pct"))
        .sort("mes")
        .to_dicts()
    )
    return faltas, evol


def historico(df):
    """Para cada agendamento, quantos agendamentos e faltas o paciente teve ANTES."""
    desf = (
        df.filter("com_desfecho")
        .with_row_index("_id")
        .sort(["paciente_id", "data_solicitacao"], nulls_last=True)
        .with_columns(
            (pl.int_range(pl.len()).over("paciente_id")).alias("hist_ag"),
            (pl.col("faltou").cast(pl.Int32).cum_sum().over("paciente_id") - pl.col("faltou").cast(pl.Int32)).alias("hist_faltas"),
        )
        .with_columns(
            pl.when(pl.col("paciente_id").is_null()).then(0).otherwise(pl.col("hist_ag")).alias("hist_ag"),
            pl.when(pl.col("paciente_id").is_null()).then(0).otherwise(pl.col("hist_faltas")).alias("hist_faltas"),
        )
    )
    return desf


def features(d):
    return d.with_columns(
        (pl.col("hist_ag").clip(0, 50).cast(pl.Float64) + 1).log().alias("hist_agendamentos_log"),
        ((pl.col("hist_faltas") + 0.19 * 2) / (pl.col("hist_ag") + 2)).alias("hist_taxa_falta"),
        (pl.col("hist_ag") == 0).cast(pl.Float64).alias("hist_primeira_vez"),
    )


def treinar_modelo(df):
    print("4/6 Treinando modelo de previsão de faltas...")
    d = features(historico(df))
    ano_teste = d["data_solicitacao"].max().year
    ano_ini = d["data_solicitacao"].min().year
    corte = datetime(ano_teste, 1, 1)
    treino = d.filter(pl.col("data_solicitacao") < corte)
    teste = d.filter(pl.col("data_solicitacao") >= corte)
    treino = treino.sample(n=min(AMOSTRA_TREINO, len(treino)), seed=SEMENTE)
    teste_amostra = teste.sample(n=min(400_000, len(teste)), seed=SEMENTE)
    periodo_treino = f"{ano_ini}–{ano_teste - 1}" if ano_teste - 1 > ano_ini else str(ano_ini)
    print(f"  treino ({periodo_treino}): {len(treino):,} | teste ({ano_teste}): {len(teste_amostra):,}")

    categorias = {c: sorted(d[c].unique().drop_nulls().to_list()) for c in CATEGORICAS}
    medias = {c: float(treino[c].mean()) for c in NUMERICAS}
    desvios = {c: float(treino[c].std()) or 1.0 for c in NUMERICAS}

    colunas = [(c, v) for c in CATEGORICAS for v in categorias[c]] + [(c, None) for c in NUMERICAS]

    def matriz(t):
        X = np.zeros((len(t), len(colunas)), dtype=np.float64)
        j = 0
        for c in CATEGORICAS:
            vals = t[c].to_numpy()
            for v in categorias[c]:
                X[:, j] = vals == v
                j += 1
        for c in NUMERICAS:
            X[:, j] = (t[c].to_numpy() - medias[c]) / desvios[c]
            j += 1
        return X

    Xtr, ytr = matriz(treino), treino["faltou"].to_numpy()
    Xte, yte = matriz(teste_amostra), teste_amostra["faltou"].to_numpy()

    lr = LogisticRegression(max_iter=1000)
    lr.fit(Xtr, ytr)
    p_lr = lr.predict_proba(Xte)[:, 1]
    auc_lr = roc_auc_score(yte, p_lr)

    # Comparação: modelo de árvores (mais complexo) - só para referência de desempenho
    def codigos(t):
        cols = [t[c].replace_strict({v: i for i, v in enumerate(categorias[c])}, default=0).to_numpy() for c in CATEGORICAS]
        cols += [t[c].to_numpy() for c in NUMERICAS]
        return np.column_stack(cols)

    hgb = HistGradientBoostingClassifier(
        categorical_features=[True] * len(CATEGORICAS) + [False] * len(NUMERICAS),
        max_iter=300, learning_rate=0.1, random_state=SEMENTE,
    )
    hgb.fit(codigos(treino), ytr)
    auc_hgb = roc_auc_score(yte, hgb.predict_proba(codigos(teste_amostra))[:, 1])
    print(f"  AUC regressão logística: {auc_lr:.3f} | AUC árvores (referência): {auc_hgb:.3f}")

    # Quanto das faltas fica concentrado nos 20% de maior risco previsto
    ordem = np.argsort(-p_lr)
    top20 = ordem[: int(0.2 * len(ordem))]
    captura20 = yte[top20].sum() / yte.sum()
    taxa_top20 = yte[top20].mean()
    taxa_geral = yte.mean()
    print(f"  Top 20% de maior risco concentram {100 * captura20:.1f}% das faltas "
          f"(taxa {100 * taxa_top20:.1f}% vs {100 * taxa_geral:.1f}% geral)")

    # Exporta coeficientes para cálculo em Python puro (API) e JavaScript (dashboard)
    coefs = lr.coef_[0]
    pesos_cat, j = {}, 0
    for c in CATEGORICAS:
        pesos_cat[c] = {}
        for v in categorias[c]:
            pesos_cat[c][v] = round(float(coefs[j]), 5)
            j += 1
    pesos_num = {}
    for c in NUMERICAS:
        pesos_num[c] = {"peso": round(float(coefs[j]), 5), "media": round(medias[c], 6), "desvio": round(desvios[c], 6)}
        j += 1

    # Importância simples: amplitude do efeito de cada variável no logit
    importancia = []
    for c in CATEGORICAS:
        w = list(pesos_cat[c].values())
        importancia.append({"variavel": ROTULOS[c], "efeito": round(max(w) - min(w), 3)})
    for c in NUMERICAS:
        faixa = float(treino[c].quantile(0.95) - treino[c].quantile(0.05)) / desvios[c]
        importancia.append({"variavel": ROTULOS[c], "efeito": round(abs(pesos_num[c]["peso"]) * faixa, 3)})
    importancia.sort(key=lambda x: -x["efeito"])

    modelo = {
        "nome": "VezCerta - previsão de falta em agendamento",
        "tipo": "regressao_logistica",
        "treinado_em": datetime.now().isoformat(timespec="seconds"),
        "dados_treino": f"agendamentos fictícios solicitados em {periodo_treino}",
        "dados_teste": f"agendamentos fictícios solicitados em {ano_teste}",
        "periodo_treino": periodo_treino,
        "ano_teste": ano_teste,
        "metricas": {
            "auc": round(auc_lr, 3),
            "auc_modelo_arvores_referencia": round(auc_hgb, 3),
            "taxa_falta_geral_pct": round(100 * taxa_geral, 1),
            "top20_captura_faltas_pct": round(100 * captura20, 1),
            "top20_taxa_falta_pct": round(100 * taxa_top20, 1),
        },
        # Limiares de classificação: "alto" = 20% de maior risco; "médio" = acima da mediana
        "limiares": {
            "alto": round(float(np.quantile(p_lr, 0.8)), 4),
            "medio": round(float(np.quantile(p_lr, 0.5)), 4),
        },
        "intercepto": round(float(lr.intercept_[0]), 5),
        "categoricas": pesos_cat,
        "numericas": pesos_num,
        "suavizacao_taxa": {"taxa_base": 0.19, "peso": 2},
        "limite_hist_agendamentos": 50,
        "rotulos": ROTULOS,
        "importancia": importancia,
    }
    return modelo, d


def prever_lote(modelo, t):
    z = np.full(len(t), modelo["intercepto"])
    for c, pesos in modelo["categoricas"].items():
        z += t[c].replace_strict(pesos, default=0.0, return_dtype=pl.Float64).to_numpy()
    for c, p in modelo["numericas"].items():
        z += p["peso"] * (t[c].to_numpy() - p["media"]) / p["desvio"]
    return 1 / (1 + np.exp(-z))


def fila_prioridade(df, hist_desf, modelo, extracao):
    print("5/6 Montando fila de prioridade...")
    status_fila = {
        "SOLICITAÇÃO / PENDENTE / REGULADOR": "Aguardando regulador",
        "SOLICITAÇÃO / REENVIADA / REGULADOR": "Reenviada ao regulador",
        "SOLICITAÇÃO / AUTORIZADA / REGULADOR": "Autorizada, aguardando vaga",
    }
    # histórico total de cada paciente (todos os desfechos conhecidos)
    h = hist_desf.group_by("paciente_id").agg(
        pl.len().alias("hist_ag"), pl.col("faltou").sum().alias("hist_faltas"))
    fila = (
        df.filter(pl.col("solicitacao_status").is_in(list(status_fila)))
        .join(h, on="paciente_id", how="left")
        .with_columns(
            pl.col("hist_ag").fill_null(0), pl.col("hist_faltas").fill_null(0),
            pl.col("solicitacao_status").replace_strict(status_fila).alias("situacao"),
            ((pl.lit(extracao) - pl.col("data_solicitacao")).dt.total_days()).alias("dias_espera"),
            pl.col("risco").replace_strict(LIMITE_DIAS, default=365).alias("limite_dias"),
        )
        .with_columns(
            (pl.col("dias_espera") - pl.col("limite_dias")).alias("dias_alem_do_prazo"),
            (pl.col("dias_espera") / pl.col("limite_dias")).round(2).alias("indice_prioridade"),
        )
    )
    fila = features(fila)
    fila = fila.with_columns(pl.Series("prob_falta", prever_lote(modelo, fila)).round(3))
    fila = fila.with_columns(
        pl.col("risco").replace_strict({r: i for i, r in enumerate(ORDEM_RISCO)}, default=9).alias("_r")
    ).sort(["indice_prioridade", "_r"], descending=[True, False])

    resumo = (
        fila.group_by("risco")
        .agg(
            pl.len().alias("na_fila"),
            (pl.col("dias_alem_do_prazo") > 0).sum().alias("fora_do_prazo"),
            pl.col("dias_espera").median().alias("mediana_dias_espera"),
        )
        .with_columns(pl.col("risco").replace_strict({r: i for i, r in enumerate(ORDEM_RISCO)}, default=9).alias("_r"))
        .sort("_r").drop("_r").to_dicts()
    )
    itens = (
        fila.head(500)
        .with_row_index("posicao", offset=1)
        .select(
            "posicao", "risco", "especialidade_full", "procedimento", "faixa_etaria", "sexo", "tipo_vaga",
            "situacao", pl.col("data_solicitacao").dt.date().cast(pl.Utf8).alias("data_solicitacao"),
            "dias_espera", "limite_dias", "dias_alem_do_prazo", "indice_prioridade", "prob_falta",
        )
        .rename({"especialidade_full": "especialidade"})
        .to_dicts()
    )
    return {
        "data_referencia": extracao.date().isoformat(),
        "total_na_fila": len(fila),
        "fora_do_prazo": int((fila["dias_alem_do_prazo"] > 0).sum()),
        "resumo_por_risco": resumo,
        "criterio": "Ordenada por dias de espera / prazo máximo do risco (maior primeiro); "
                    "empate resolvido pela gravidade. Prazos: " + json.dumps(LIMITE_DIAS, ensure_ascii=False),
        "itens": itens,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=RAIZ / "db_ficticio", help="pasta com os .parquet de agendamentos")
    args = ap.parse_args()
    SAIDA_API.mkdir(parents=True, exist_ok=True)

    df = carregar(args.db)
    ind, extracao = indicadores(df)
    faltas, evol = tabelas_faltas(df)
    modelo, hist_desf = treinar_modelo(df)
    ind["modelo_auc"] = modelo["metricas"]["auc"]
    fila = fila_prioridade(df, hist_desf, modelo, extracao)
    ind["fila_total"] = fila["total_na_fila"]
    ind["fila_fora_do_prazo"] = fila["fora_do_prazo"]

    print("6/6 Salvando arquivos...")
    salvar_json("indicadores.json", ind)
    salvar_json("faltas.json", faltas)
    salvar_json("evolucao.json", evol)
    salvar_json("fila.json", fila)
    salvar_json("modelo_faltas.json", modelo)

    opcoes = {c: sorted(modelo["categoricas"][c].keys()) for c in modelo["categoricas"]}
    pacote = {"indicadores": ind, "faltas": faltas, "evolucao": evol,
              "fila": {k: v for k, v in fila.items() if k != "itens"} | {"itens": fila["itens"][:100]},
              "modelo": modelo, "opcoes": opcoes}
    js = "// Gerado por preparacao/preparar_dados.py - não editar à mão\nwindow.VEZCERTA = " + \
         json.dumps(pacote, ensure_ascii=False, default=str) + ";\n"
    (SAIDA_DASH / "dados.js").write_text(js, encoding="utf-8")
    print(f"  -> dashboard/dados.js ({len(js) / 1024:.0f} KB)")
    print("Pronto.")


if __name__ == "__main__":
    main()
