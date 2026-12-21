"""
VezCerta - API de apoio à regulação ambulatorial do SUS.

Rotas públicas (somente leitura, dados agregados e sem identificação de pacientes):
    GET  /                  informações da API
    GET  /healthz           status
    GET  /indicadores       números gerais da regulação
    GET  /faltas            faltas por especialidade, faixa etária, risco...
    GET  /evolucao          série mensal de solicitações e faltas
    GET  /modelo            métricas e fatores do modelo de previsão de faltas
    GET  /opcoes            valores aceitos em /prever-falta
    POST /prever-falta      probabilidade de um agendamento terminar em falta

Rota protegida (JWT):
    POST /token             obtém o token (usuário e senha)
    GET  /fila              fila de prioridade completa, com filtros

Documentação interativa: /docs
"""
import json
import math
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import jwt
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

DADOS = Path(__file__).resolve().parent / "dados"


def _ler(nome):
    return json.loads((DADOS / nome).read_text(encoding="utf-8"))


INDICADORES = _ler("indicadores.json")
FALTAS = _ler("faltas.json")
EVOLUCAO = _ler("evolucao.json")
FILA = _ler("fila.json")
MODELO = _ler("modelo_faltas.json")
OPCOES = {c: sorted(v.keys()) for c, v in MODELO["categoricas"].items()}

# Configuração por variáveis de ambiente (definidas no Render)
JWT_SEGREDO = os.getenv("VEZCERTA_JWT_SECRET") or secrets.token_urlsafe(32)
JWT_MINUTOS = int(os.getenv("VEZCERTA_JWT_MINUTOS", "60"))
USUARIO = os.getenv("VEZCERTA_USUARIO", "avaliador")
SENHA = os.getenv("VEZCERTA_SENHA", "vezcerta2026")
ORIGENS = [o.strip() for o in os.getenv("VEZCERTA_CORS", "*").split(",") if o.strip()]

app = FastAPI(
    title="VezCerta API",
    description=(
        "Apoio à regulação ambulatorial do SUS: indicadores de absenteísmo, "
        "fila de prioridade por risco e prazo, e previsão de faltas em agendamentos. "
        "ATENÇÃO: todos os dados são 100% fictícios, gerados por script para demonstração. "
        "Ferramenta de apoio à gestão: não faz diagnóstico e não substitui profissional de saúde."
    ),
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=ORIGENS, allow_methods=["GET", "POST"], allow_headers=["*"])


# ---------------------------------------------------------------- modelo
class Agendamento(BaseModel):
    especialidade: str = Field(..., examples=["ULTRASSONOGRAFIA"])
    procedimento_tipo: Optional[str] = Field(None, examples=["EXAME"])
    risco: str = Field("AZUL", examples=["AMARELO"])
    faixa_etaria: str = Field(..., examples=["15-29"])
    sexo: Optional[str] = Field(None, examples=["FEMININO"])
    tipo_vaga: str = Field("PRIMEIRA VEZ", examples=["PRIMEIRA VEZ"])
    agendamentos_anteriores: int = Field(0, ge=0, examples=[4])
    faltas_anteriores: int = Field(0, ge=0, examples=[2])


def prever(a: Agendamento) -> dict:
    """Regressão logística exportada de preparacao/preparar_dados.py."""
    if a.faltas_anteriores > a.agendamentos_anteriores:
        raise HTTPException(422, "faltas_anteriores não pode ser maior que agendamentos_anteriores")
    entrada = a.model_dump()
    for campo, aceitos in OPCOES.items():
        if entrada[campo] is not None:
            entrada[campo] = entrada[campo].upper()
        if entrada[campo] is None and campo in ("sexo", "procedimento_tipo"):
            continue  # não informado: efeito neutro
        if entrada[campo] not in aceitos:
            raise HTTPException(422, f"Valor inválido para '{campo}'. Aceitos: {aceitos}")

    suav = MODELO["suavizacao_taxa"]
    ag, fa = a.agendamentos_anteriores, a.faltas_anteriores
    numericas = {
        "hist_agendamentos_log": math.log(min(ag, MODELO["limite_hist_agendamentos"]) + 1),
        "hist_taxa_falta": (fa + suav["taxa_base"] * suav["peso"]) / (ag + suav["peso"]),
        "hist_primeira_vez": 1.0 if ag == 0 else 0.0,
    }
    z = MODELO["intercepto"]
    contrib = []
    for campo, pesos in MODELO["categoricas"].items():
        media = sum(pesos.values()) / len(pesos)
        w = pesos[entrada[campo]] if entrada[campo] is not None else media
        z += w
        contrib.append((MODELO["rotulos"][campo], entrada[campo] or "não informado", w - media))
    for campo, p in MODELO["numericas"].items():
        efeito = p["peso"] * (numericas[campo] - p["media"]) / p["desvio"]
        z += efeito
        contrib.append((MODELO["rotulos"][campo], round(numericas[campo], 3), efeito))
    prob = 1 / (1 + math.exp(-z))

    lim = MODELO["limiares"]
    if prob >= lim["alto"]:
        nivel = "ALTO"
        acao = ("Enviar pedido de confirmação por WhatsApp ou SMS 72h antes (responder SIM ou NÃO). "
                "Sem resposta em 24h, novo envio; se ainda sem confirmação, oferecer a vaga "
                "ao próximo paciente da fila de prioridade.")
    elif prob >= lim["medio"]:
        nivel = "MÉDIO"
        acao = "Enviar lembrete por WhatsApp ou SMS 48h e 24h antes, com opção de desmarcar."
    else:
        nivel = "BAIXO"
        acao = "Lembrete padrão por WhatsApp ou SMS 24h antes."
    contrib.sort(key=lambda c: -abs(c[2]))
    return {
        "probabilidade_falta": round(prob, 4),
        "nivel_risco_falta": nivel,
        "acao_recomendada": acao,
        "taxa_falta_media": MODELO["metricas"]["taxa_falta_geral_pct"] / 100,
        "principais_fatores": [
            {"fator": n, "valor": v, "efeito": "aumenta" if e > 0 else "reduz", "intensidade": round(abs(e), 3)}
            for n, v, e in contrib[:4]
        ],
    }


# ---------------------------------------------------------------- auth
class Login(BaseModel):
    usuario: str
    senha: str


bearer = HTTPBearer(auto_error=False)


def exigir_token(cred: Optional[HTTPAuthorizationCredentials] = Depends(bearer)):
    if cred is None:
        raise HTTPException(401, "Token não informado. Use POST /token.")
    try:
        return jwt.decode(cred.credentials, JWT_SEGREDO, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expirado.")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Token inválido.")


# ---------------------------------------------------------------- rotas
@app.get("/", tags=["Geral"])
def raiz():
    return {
        "projeto": "VezCerta",
        "descricao": "A vez certa para quem não pode esperar. Apoio à regulação ambulatorial do SUS.",
        "documentacao": "/docs",
        "rotas": ["/indicadores", "/faltas", "/evolucao", "/modelo", "/opcoes", "/prever-falta", "/token", "/fila"],
    }


@app.get("/healthz", tags=["Geral"])
def healthz():
    return {"status": "ok"}


@app.get("/indicadores", tags=["Indicadores"])
def indicadores():
    return INDICADORES


@app.get("/faltas", tags=["Indicadores"])
def faltas():
    return FALTAS


@app.get("/evolucao", tags=["Indicadores"])
def evolucao():
    return EVOLUCAO


@app.get("/modelo", tags=["Previsão de faltas"])
def modelo():
    return {k: MODELO[k] for k in ("nome", "tipo", "treinado_em", "dados_treino", "dados_teste",
                                   "metricas", "limiares", "importancia")}


@app.get("/opcoes", tags=["Previsão de faltas"])
def opcoes():
    return OPCOES


@app.post("/prever-falta", tags=["Previsão de faltas"])
def prever_falta(agendamento: Agendamento):
    return prever(agendamento)


@app.post("/token", tags=["Acesso"])
def token(login: Login):
    if not (secrets.compare_digest(login.usuario, USUARIO) and secrets.compare_digest(login.senha, SENHA)):
        raise HTTPException(401, "Usuário ou senha inválidos.")
    exp = datetime.now(timezone.utc) + timedelta(minutes=JWT_MINUTOS)
    return {"token": jwt.encode({"sub": login.usuario, "exp": exp}, JWT_SEGREDO, algorithm="HS256"),
            "expira_em_minutos": JWT_MINUTOS}


@app.get("/fila", tags=["Fila de prioridade"])
def fila(
    risco: Optional[str] = Query(None, description="VERMELHO, AMARELO, VERDE ou AZUL"),
    especialidade: Optional[str] = Query(None, description="trecho do nome da especialidade"),
    limite: int = Query(50, ge=1, le=500),
    _=Depends(exigir_token),
):
    itens = FILA["itens"]
    if risco:
        itens = [i for i in itens if i["risco"] == risco.upper()]
    if especialidade:
        itens = [i for i in itens if especialidade.upper() in (i["especialidade"] or "")]
    return {k: v for k, v in FILA.items() if k != "itens"} | {"retornados": len(itens[:limite]), "itens": itens[:limite]}
