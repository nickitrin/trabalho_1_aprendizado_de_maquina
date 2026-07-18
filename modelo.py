# EEL891 - 2026.01 - Trabalho 1
# Classificador de risco de credito (inadimplencia)
#
# Uso:
#   python modelo.py   -> valida por CV repetida e gera resposta.csv
#
# Estrategia:
#   Ensemble por MEDIA SIMPLES (pesos iguais) de dois gradient boostings
#   com implementacoes diferentes -- XGBoost e CatBoost. Uma versao anterior
#   incluia tambem LightGBM e HistGradientBoosting, mas a validacao cruzada
#   mostrou que os dois modelos mais fracos (acuracia OOF ~0.600) diluiam os
#   dois mais fortes (~0.609): o par XGBoost+CatBoost supera o ensemble de
#   quatro em todas as sementes de validacao testadas.
#
# Observacao metodologica:
#   O problema tem sinal fraco (a variavel mais preditiva, idade, tem
#   correlacao ~0.12 com o alvo; as demais < 0.05) e as classes sao
#   perfeitamente balanceadas (50/50). Por isso a acuracia atingivel fica
#   proxima de 0.61. A validacao abaixo (5-fold repetida em varias sementes,
#   com as probabilidades OOF promediadas entre as sementes) da uma
#   estimativa honesta -- consistente com o desempenho no leaderboard,
#   cuja parcela publica tem alta variancia amostral (~1% de desvio-padrao
#   em ~2500 casos).

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import xgboost as xgb
from catboost import CatBoostClassifier

RANDOM_STATE = 42
CV_SEEDS = [42, 123, 777]  # sementes de validacao cruzada (estimativa honesta)
SEEDS_FINAIS = [42, 123, 777, 2024, 31337]  # media no treino final (menos variancia)
N_FOLDS = 5

# ---------------------------------------------------------------- carga

train = pd.read_csv("conjunto_de_treinamento.csv")
test = pd.read_csv("conjunto_de_teste.csv")

y = train["inadimplente"].values
test_ids = test["id_solicitante"].values

# ---------------------------------------------------------- pre-processamento

DROP = [
    "id_solicitante",
    "inadimplente",
    "grau_instrucao",          # constante no treinamento
    "possui_telefone_celular", # constante no treinamento
    "tipo_endereco",           # quase constante (99.4% em um valor)
]

CATEGORICAS = [
    "produto_solicitado",
    "dia_vencimento",
    "forma_envio_solicitacao",
    "sexo",
    "estado_civil",
    "nacionalidade",
    "estado_onde_nasceu",
    "estado_onde_reside",
    "estado_onde_trabalha",
    "possui_telefone_residencial",
    "codigo_area_telefone_residencial",
    "codigo_area_telefone_trabalho",
    "tipo_residencia",
    "vinculo_formal_com_empresa",
    "possui_telefone_trabalho",
    "profissao",
    "ocupacao",
    "profissao_companheiro",
    "grau_instrucao_companheiro",
    "local_onde_reside",
    "local_onde_trabalha",
]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # limpeza de strings vazias / espacos
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) == "str":
            df[c] = df[c].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})

    # sexo: ' ' e 'N' viram categoria unica de "nao informado"
    df["sexo"] = df["sexo"].fillna("N")

    # ------------------------------ atributos derivados
    df["renda_total"] = df["renda_mensal_regular"] + df["renda_extra"]
    df["tem_renda_extra"] = (df["renda_extra"] > 0).astype(int)
    df["tem_patrimonio"] = (df["valor_patrimonio_pessoal"] > 0).astype(int)
    df["patrimonio_sobre_renda"] = df["valor_patrimonio_pessoal"] / (df["renda_total"] + 1)
    df["renda_por_dependente"] = df["renda_total"] / (df["qtde_dependentes"] + 1)
    df["qtde_cartoes"] = (
        df["possui_cartao_visa"]
        + df["possui_cartao_mastercard"]
        + df["possui_cartao_diners"]
        + df["possui_cartao_amex"]
        + df["possui_outros_cartoes"]
    )

    # coerencia geografica
    df["nasceu_onde_reside"] = (
        (df["estado_onde_nasceu"] == df["estado_onde_reside"])
        & df["estado_onde_nasceu"].notna()
    ).astype(int)
    df["trabalha_onde_reside"] = (
        (df["estado_onde_trabalha"] == df["estado_onde_reside"])
        & df["estado_onde_trabalha"].notna()
    ).astype(int)
    df["informou_estado_trabalho"] = df["estado_onde_trabalha"].notna().astype(int)
    df["mesmo_ddd_casa_trabalho"] = (
        (df["codigo_area_telefone_residencial"] == df["codigo_area_telefone_trabalho"])
        & df["codigo_area_telefone_trabalho"].notna()
    ).astype(int)
    df["local_trabalho_igual_residencia"] = (
        df["local_onde_trabalha"] == df["local_onde_reside"]
    ).astype(int)

    # flags de dado faltante (o padrao de preenchimento carrega informacao)
    df["informou_profissao"] = df["profissao"].notna().astype(int)
    df["informou_companheiro"] = df["profissao_companheiro"].notna().astype(int)

    return df


train = preprocess(train)
test = preprocess(test)

feature_cols = [c for c in train.columns if c not in DROP]
X = train[feature_cols].copy()
X_test = test[feature_cols].copy()

# categoricas -> dtype category com categorias unificadas treino+teste
# (valores convertidos p/ string: categorias float nao sao aceitas pelo XGBoost)
for c in CATEGORICAS:
    X[c] = X[c].astype("string").astype(object)
    X_test[c] = X_test[c].astype("string").astype(object)
    both = pd.concat([X[c], X_test[c]], axis=0).astype("category")
    X[c] = pd.Categorical(X[c], categories=both.cat.categories)
    X_test[c] = pd.Categorical(X_test[c], categories=both.cat.categories)

# demais colunas numericas
for c in feature_cols:
    if c not in CATEGORICAS:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
        X_test[c] = pd.to_numeric(X_test[c], errors="coerce").astype(float)

# CatBoost exige categoricas sem NaN (string)
X_cb = X.copy()
X_test_cb = X_test.copy()
for c in CATEGORICAS:
    X_cb[c] = X_cb[c].astype(object).astype(str).fillna("NA")
    X_test_cb[c] = X_test_cb[c].astype(object).astype(str).fillna("NA")
CAT_IDX = [X_cb.columns.get_loc(c) for c in CATEGORICAS]


# ---------------------------------------------------------------- modelos

def make_xgb(seed=RANDOM_STATE):
    # reg_lambda=20: valor escolhido por varredura em CV repetida (5-fold x 2
    # sementes) -- melhora o modelo isolado e o ensemble de forma consistente
    # nas duas sementes; o plato vai de 20 a 50.
    return xgb.XGBClassifier(
        n_estimators=900, learning_rate=0.02, max_depth=5,
        min_child_weight=8, subsample=0.85, colsample_bytree=0.7,
        reg_alpha=1.0, reg_lambda=20.0, enable_categorical=True,
        tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0)


def make_cb(seed=RANDOM_STATE):
    # configuracao confirmada por varredura (depth 5/6/7, l2 3/10/30,
    # lr 0.03/0.05): nenhuma variante supera esta.
    return CatBoostClassifier(
        iterations=1200, learning_rate=0.03, depth=6, l2_leaf_reg=10,
        cat_features=CAT_IDX, random_seed=seed, verbose=0,
        allow_writing_files=False)


# (nome, fabrica, X_treino, X_teste) -- todos entram com o MESMO peso
ENSEMBLE = [
    ("xgb", make_xgb, X, X_test),
    ("cb", make_cb, X_cb, X_test_cb),
]
PESO = 1.0 / len(ENSEMBLE)

# --------------------------------------------------- validacao cruzada honesta
# 5-fold repetido em CV_SEEDS; as probabilidades OOF sao promediadas entre as
# sementes de CV antes de binarizar (media = estimativa de menor variancia).

oof_proba = np.zeros(len(X))
for seed in CV_SEEDS:
    oof_seed = np.zeros(len(X))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for idx_tr, idx_va in skf.split(X, y):
        for _, make_model, XX, _ in ENSEMBLE:
            model = make_model(seed)
            model.fit(XX.iloc[idx_tr], y[idx_tr])
            oof_seed[idx_va] += PESO * model.predict_proba(XX.iloc[idx_va])[:, 1]
    acc_seed = accuracy_score(y, (oof_seed >= 0.5).astype(int))
    print(f"  [seed={seed}] acuracia OOF do ensemble: {acc_seed:.4f}", flush=True)
    oof_proba += oof_seed / len(CV_SEEDS)

oof_acc = accuracy_score(y, (oof_proba >= 0.5).astype(int))
print(f"Acuracia OOF do ensemble ({N_FOLDS}-fold x {len(CV_SEEDS)} sementes): {oof_acc:.4f}")

# ------------------------------------------- treino final + submissao
# cada modelo e treinado com varias sementes e as probabilidades sao
# promediadas (reduz a variancia da previsao final).

proba_test = np.zeros(len(X_test))
for _, make_model, XX, XX_test in ENSEMBLE:
    proba_modelo = np.zeros(len(X_test))
    for seed in SEEDS_FINAIS:
        model = make_model(seed)
        model.fit(XX, y)
        proba_modelo += model.predict_proba(XX_test)[:, 1]
    proba_test += PESO * proba_modelo / len(SEEDS_FINAIS)

pred = (proba_test >= 0.5).astype(int)

resposta = pd.DataFrame({"id_solicitante": test_ids, "inadimplente": pred})
resposta.to_csv("resposta.csv", index=False)
print(f"resposta.csv gravado ({len(resposta)} linhas, "
      f"{resposta['inadimplente'].mean():.1%} previstos inadimplentes)")
