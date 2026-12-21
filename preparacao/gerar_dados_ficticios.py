"""
VezCerta - gerador de dados 100% FICTÍCIOS de regulação ambulatorial.

Nenhum registro corresponde a uma pessoa real. Os pacientes, códigos e datas
são sorteados. Os parâmetros (taxas de falta por especialidade, distribuição
de risco etc.) foram definidos pela autora, inspirados em ordens de grandeza
divulgadas publicamente (ex.: auditoria do TCE-SP de dez/2026, que apontou
21,6% de faltas nas 10 especialidades mais procuradas e 26,7% em dermatologia).

Gera, no mesmo formato usado por preparar_dados.py:
    db_ficticio/solicitacao-000000000000.parquet
    db_ficticio/procedimento-000000000000.parquet

Uso:
    python preparacao/gerar_dados_ficticios.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "db_ficticio"
SEMENTE = 2026
N_PACIENTES = 140_000
INICIO = datetime(2023, 1, 1)
FIM = datetime(2025, 12, 31)
EXTRACAO = datetime(2026, 1, 5)   # data de referência da fila

# especialidade: (peso na demanda, taxa base de falta, tipo, [procedimentos fictícios])
ESPECIALIDADES = {
    "OFTALMOLOGIA":         (14, 0.11, "CONSULTA", ["CONSULTA EM OFTALMOLOGIA - GERAL", "CONSULTA EM OFTALMOLOGIA - RETINA"]),
    "FISIOTERAPIA":         (12, 0.12, "CONSULTA", ["SESSÃO DE FISIOTERAPIA - ORTOPÉDICA", "SESSÃO DE FISIOTERAPIA - NEUROLÓGICA"]),
    "ULTRASSONOGRAFIA":     (8,  0.31, "EXAME",    ["ULTRASSONOGRAFIA DE ABDOME TOTAL", "ULTRASSONOGRAFIA DE TIREOIDE"]),
    "DERMATOLOGIA":         (5,  0.27, "CONSULTA", ["CONSULTA EM DERMATOLOGIA - GERAL"]),
    "PSICOLOGIA":           (6,  0.26, "CONSULTA", ["ATENDIMENTO EM PSICOLOGIA - INDIVIDUAL", "ATENDIMENTO EM PSICOLOGIA - FAMILIAR"]),
    "NUTRIÇÃO":             (4,  0.29, "CONSULTA", ["CONSULTA EM NUTRIÇÃO"]),
    "CARDIOLOGIA":          (5,  0.17, "CONSULTA", ["CONSULTA EM CARDIOLOGIA - GERAL"]),
    "ENDOCRINOLOGIA":       (4,  0.20, "CONSULTA", ["CONSULTA EM ENDOCRINOLOGIA - DIABETES"]),
    "ORTOPEDIA":            (6,  0.21, "CONSULTA", ["CONSULTA EM ORTOPEDIA - JOELHO", "CONSULTA EM ORTOPEDIA - COLUNA"]),
    "GINECOLOGIA":          (4,  0.23, "CONSULTA", ["CONSULTA EM GINECOLOGIA - GERAL"]),
    "NEUROLOGIA":           (3,  0.20, "CONSULTA", ["CONSULTA EM NEUROLOGIA - GERAL"]),
    "UROLOGIA":             (3,  0.19, "CONSULTA", ["CONSULTA EM UROLOGIA - GERAL"]),
    "PSIQUIATRIA":          (3,  0.22, "CONSULTA", ["CONSULTA EM PSIQUIATRIA - GERAL"]),
    "ODONTOLOGIA":          (4,  0.22, "CONSULTA", ["CONSULTA EM ODONTOLOGIA - ENDODONTIA"]),
    "OTORRINOLARINGOLOGIA": (2,  0.21, "CONSULTA", ["CONSULTA EM OTORRINOLARINGOLOGIA"]),
    "MAMOGRAFIA":           (3,  0.24, "EXAME",    ["MAMOGRAFIA BILATERAL"]),
    "CIRURGIA":             (3,  0.16, "CIRURGIA", ["AVALIAÇÃO PARA CIRURGIA GERAL", "AVALIAÇÃO PARA CIRURGIA VASCULAR"]),
    "REABILITAÇÃO":         (4,  0.17, "CONSULTA", ["REABILITAÇÃO AUDITIVA", "REABILITAÇÃO INTELECTUAL"]),
}
FAIXAS = ["0-14", "15-29", "30-44", "45-59", "60-74", "75+"]
PESO_FAIXA = [0.09, 0.08, 0.13, 0.24, 0.32, 0.14]
EFEITO_FAIXA = [0.15, 0.45, 0.30, 0.05, -0.25, -0.20]   # no logit da falta
RISCOS = ["AZUL", "VERDE", "AMARELO", "VERMELHO"]
PESO_RISCO = [0.80, 0.09, 0.08, 0.03]
EFEITO_RISCO = [0.0, 0.25, 0.22, -0.10]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(SEMENTE)
    SAIDA.mkdir(exist_ok=True)

    # ---- procedimentos fictícios
    procs = []
    codigo = 9_000_001
    for esp, (_, _, tipo, nomes) in ESPECIALIDADES.items():
        for nome in nomes:
            procs.append({"procedimento_sisreg_id": str(codigo), "procedimento": nome,
                          "procedimento_tipo": tipo, "procedimento_especialidade": esp})
            codigo += 1
    proc = pl.DataFrame(procs)

    esp_nomes = list(ESPECIALIDADES)
    esp_peso = np.array([v[0] for v in ESPECIALIDADES.values()], float)
    esp_peso /= esp_peso.sum()
    esp_base = np.array([v[1] for v in ESPECIALIDADES.values()])
    procs_por_esp = {e: proc.filter(pl.col("procedimento_especialidade") == e)["procedimento_sisreg_id"].to_list() for e in esp_nomes}

    # ---- pacientes fictícios
    pid = np.array([f"{x:032x}" for x in rng.integers(0, 2**63, N_PACIENTES)]) + \
          np.array([f"{x:032x}" for x in rng.integers(0, 2**63, N_PACIENTES)])
    sexo = rng.choice(["FEMININO", "MASCULINO"], N_PACIENTES, p=[0.64, 0.36])
    faixa_i = rng.choice(len(FAIXAS), N_PACIENTES, p=PESO_FAIXA)
    propensao = rng.normal(0, 0.9, N_PACIENTES)          # hábito individual de faltar
    n_ag = np.minimum(rng.geometric(0.33, N_PACIENTES), 25)

    # ---- agendamentos
    idx = np.repeat(np.arange(N_PACIENTES), n_ag)
    n = len(idx)
    dias_total = (FIM - INICIO).days
    # demanda crescente ao longo do tempo
    t = rng.beta(1.6, 1.0, n)
    data_sol = np.array([INICIO + timedelta(days=float(d)) for d in t * dias_total], dtype="datetime64[us]")
    data_sol = data_sol + (rng.integers(7 * 3600, 18 * 3600, n) * 1_000_000).astype("timedelta64[us]")
    esp_i = rng.choice(len(esp_nomes), n, p=esp_peso)
    risco_i = rng.choice(len(RISCOS), n, p=PESO_RISCO)
    # coerência clínica: ginecologia e mamografia só para pacientes do sexo feminino a partir de 15 anos
    # (mamografia a partir de 30); os demais casos sorteados vão para urologia/ultrassonografia
    fem = sexo[idx] == "FEMININO"
    fx = faixa_i[idx]
    i_gine, i_mamo = esp_nomes.index("GINECOLOGIA"), esp_nomes.index("MAMOGRAFIA")
    esp_i = np.where((esp_i == i_gine) & ~(fem & (fx >= 1)), esp_nomes.index("UROLOGIA"), esp_i)
    esp_i = np.where((esp_i == i_mamo) & ~(fem & (fx >= 2)), esp_nomes.index("ULTRASSONOGRAFIA"), esp_i)

    df = pl.DataFrame({
        "pac": idx, "paciente_id": pid[idx], "paciente_sexo": sexo[idx],
        "paciente_faixa_etaria": np.array(FAIXAS)[faixa_i[idx]], "data_solicitacao": data_sol,
        "esp_i": esp_i, "risco_i": risco_i,
    }).with_columns(pl.col("data_solicitacao").cast(pl.Datetime("us")))
    df = df.with_columns(
        pl.col("esp_i").map_elements(lambda i: esp_nomes[i], return_dtype=pl.Utf8).alias("especialidade"),
    ).sort(["pac", "data_solicitacao"])
    # primeira vez na especialidade x retorno
    df = df.with_columns(
        (pl.int_range(pl.len()).over(["pac", "esp_i"]) == 0).alias("primeira"),
        (pl.int_range(pl.len()).over("pac")).alias("ordem"),
    )
    proc_escolhido = [procs_por_esp[e][int(r * len(procs_por_esp[e]))]
                      for e, r in zip(df["especialidade"].to_list(), rng.random(len(df)))]
    df = df.with_columns(pl.Series("procedimento_sisreg_id", proc_escolhido))

    # ---- desfecho: falta ou comparecimento
    pac = df["pac"].to_numpy()
    logit = (np.log(esp_base[df["esp_i"].to_numpy()] / (1 - esp_base[df["esp_i"].to_numpy()]))
             + np.array(EFEITO_FAIXA)[faixa_i[pac]]
             + np.array(EFEITO_RISCO)[df["risco_i"].to_numpy()]
             + np.where(df["primeira"].to_numpy(), 0.35, -0.15)
             + propensao[pac] - 0.35)
    p_falta = 1 / (1 + np.exp(-logit))
    faltou = rng.random(len(df)) < p_falta

    sorte = rng.random(len(df))
    dias_ate_extracao = (np.datetime64(EXTRACAO, "us") - df["data_solicitacao"].to_numpy().astype("datetime64[us]")).astype("timedelta64[D]").astype(int)
    status = np.where(faltou, "AGENDAMENTO / FALTA / EXECUTANTE", "AGENDAMENTO / CONFIRMADO / EXECUTANTE")
    status = np.where(sorte < 0.08, "AGENDAMENTO / PENDENTE CONFIRMAÇÃO / EXECUTANTE", status)
    status = np.where((sorte >= 0.08) & (sorte < 0.11), "AGENDAMENTO / CANCELADO / SOLICITANTE", status)
    status = np.where((sorte >= 0.11) & (sorte < 0.125), "SOLICITAÇÃO / CANCELADA / SOLICITANTE", status)
    # solicitações ainda na fila: a chance de ainda estar esperando cai com o tempo,
    # e cai muito mais rápido para os casos graves (a regulação atende primeiro quem é mais grave)
    TAU_FILA = np.array([140.0, 70.0, 30.0, 10.0])[df["risco_i"].to_numpy()]   # AZUL, VERDE, AMARELO, VERMELHO (ordem de RISCOS)
    PESO_FILA = np.array([0.25, 0.4, 0.5, 0.6])[df["risco_i"].to_numpy()]
    na_fila = rng.random(len(df)) < PESO_FILA * np.exp(-np.maximum(dias_ate_extracao, 0) / TAU_FILA)
    sub = rng.random(len(df))
    status = np.where(na_fila & (sub < 0.25), "SOLICITAÇÃO / PENDENTE / REGULADOR", status)
    status = np.where(na_fila & (sub >= 0.25) & (sub < 0.55), "SOLICITAÇÃO / REENVIADA / REGULADOR", status)
    status = np.where(na_fila & (sub >= 0.55), "SOLICITAÇÃO / AUTORIZADA / REGULADOR", status)

    atualiz = df["data_solicitacao"].to_numpy().astype("datetime64[us]") + \
        (rng.gamma(2.0, 20.0, len(df)) * 86400 * 1e6).astype("timedelta64[us]")
    atualiz = np.minimum(atualiz, np.datetime64(EXTRACAO, "us"))

    sol = pl.DataFrame({
        "paciente_id": df["paciente_id"], "paciente_sexo": df["paciente_sexo"],
        "paciente_faixa_etaria": df["paciente_faixa_etaria"],
        "solicitacao_id": [f"F{i:09d}" for i in range(len(df))],
        "data_solicitacao": df["data_solicitacao"],
        "data_atualizacao": pl.Series(atualiz).cast(pl.Datetime("us")),
        "solicitacao_status": status,
        "solicitacao_risco": np.array(RISCOS)[df["risco_i"].to_numpy()],
        "procedimento_sisreg_id": df["procedimento_sisreg_id"],
        "vaga_solicitada_tp": np.where(df["primeira"].to_numpy(), "1 VEZ", "RETORNO"),
    })
    sol.write_parquet(SAIDA / "solicitacao-000000000000.parquet")
    proc.write_parquet(SAIDA / "procedimento-000000000000.parquet")
    print(f"{len(sol):,} agendamentos fictícios de {N_PACIENTES:,} pacientes fictícios -> {SAIDA.name}/")


if __name__ == "__main__":
    main()
