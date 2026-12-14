"""Preparação de dados do projeto ANSR (fase 3 da CRISP-DM).

O módulo segue as tarefas da fase:

    1. Configuração        constantes e listas de variáveis
    2. Limpeza             tabelas de acidentes e de condutores
    3. Construção          variáveis derivadas (tempo e pessoas envolvidas)
    4. Integração          divisão temporal e coordenadas em falta
    5. Seleção             cobertura das variáveis em treino e teste
    6. Formatação          matrizes para os algoritmos (classe `Task`)
    7. Perda simulada      usada na fase de Modeling

Regra principal: tudo o que aprende parâmetros com os dados (centroides, medianas, categorias, escala)
é ajustado apenas com o conjunto de treino.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==================================================================================================
# 1. Configuração
# ==================================================================================================
KEY = ["Year_File", "Id. Acidente"]
RANDOM_STATE = 42
TRAIN_FRACTION = 0.70
MIN_CATEGORY_FREQUENCY = 0.002      # categorias com menos de 0,2% dos registos são agrupadas no one-hot
MIN_COVERAGE, MAX_DRIFT = 50, 20    # % mínima de valores informativos e deriva máxima treino/teste (p.p.)

# --- Rótulos e marcadores de ausência -------------------------------------------------------------
MISSING_MARKERS = {"", "na", "n/a", "null", "none", "nan", "s/d", "sem dados", "-", "nd", "n/d", "não definido",
                   "nao definido", "desconhecido", "ignorado", "ignorada", "sem informação", "sem informacao"}

# Rótulos que diferem por gralhas ou por mudanças de nomenclatura em 2024 (e não só por maiúsculas/espaços)
LABEL_ALIASES = {
    "Luminosidade": {"Pleno dia": "Em pleno dia", "Sol escandeante": "Sol encandeante"},
    "Entidades Fiscalizadoras": {"GNR": "Guarda Nacional Republicana", "PSP": "Polícia de Segurança Pública", "8.5": np.nan},
    "Marca Via": {"Com marcas - separadores de sentido de trânsito": "Com marcas - separadoras de sentido de trânsito",
                  "Com marcas - separadores de sentido e de vias de trânsito":
                      "Com marcas - separadoras de sentido e de vias de trânsito"},
    "Características Tecnicas1": {"Autoestrada com separador": "Auto-estrada", "Outra via com separador": "Outra via"},
    "Sinais": {"Não aplicável": np.nan},    # até 2023 «sem sinal» era vazio (~47%); em 2024 passa a «Não aplicável»
}

# --- Vítimas: o nome de cada indicador muda com o ano (só uma variante está preenchida) -------------
VICTIM_COLUMNS = {
    "mortos": ["Num. Mortos a 30 dias", "VM 30 dias", "VM a 30 dias", "Num. Mortos a 30 dias SUM"],
    "feridos_graves": ["Num. Feridos graves a 30 dias", "FG a 30 dias", "Num. Feridos graves a 30 dias SUM"],
    "feridos_ligeiros": ["Num. Feridos ligeiros a 30 dias", "FL a 30 dias", "Num. Feridos ligeiros a 30 dias SUM"],
}
OUTCOME_COLUMNS = ["mortos", "feridos_graves", "feridos_ligeiros", "gravidade", "mortal", "grave_ou_mortal"]

# --- Condutores e veículos ------------------------------------------------------------------------
INJURY_ORDER = ["Ileso", "Ferido leve", "Ferido grave", "Morto"]
AGE_ORDER = ["<=5", "6-9", "10-14", "15-17", "18-20", "21-24", "25-29", "30-34", "35-39", "40-44", "45-49",
             "50-54", "55-59", "60-64", "65-69", "70-74", ">=75"]
AGE_MIDPOINT = dict(zip(AGE_ORDER, [3, 7.5, 12, 16, 19, 22.5, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 80]))
VEHICLE_FAMILIES = {"Ligeiro": "ligeiro", "Pesado": "pesado", "Motociclo/ciclomotor": "motociclo|ciclomotor|quadriciclo|triciclo",
                    "Velocípede": "velocípede", "Outro": "agrícola|industrial|carris|animal"}
INVOLVEMENT_FLAGS = {"envolve_motociclo": "Motociclo/ciclomotor", "envolve_velocipede": "Velocípede", "envolve_pesado": "Pesado"}

# --- Limites de plausibilidade e caixas geográficas (lat_min, lat_max, lon_min, lon_max) ----------
MAINLAND_BOX = (36.8, 42.2, -9.7, -6.0)
ISLAND_BOXES = [(32.3, 33.3, -17.4, -16.2), (36.9, 39.8, -31.4, -24.9)]
KM_MIN, KM_MAX, VEHICLE_YEAR_MIN = 0.1, 750, 1930

# --- Variáveis candidatas -------------------------------------------------------------------------
ACCIDENT_CATEGORICAL = [
    "Natureza", "Tipos Vias", "Luminosidade", "Factores Atmosféricos", "Cond Aderência", "Tipo Piso", "Localizações",
    "Intersecção Vias", "Traçado 1", "Traçado 2", "Marca Via", "Sinais", "Sinais Luminosos", "Obras Arte", "Obstáculos",
    "Sentidos", "Reg Circulação1", "Estado Conservação", "Via Trânsito", "Entidades Fiscalizadoras",
    "Características Tecnicas1", "Distrito"]
ACCIDENT_NUMERIC = ["vel_local", "km"]
DERIVED_NUMERIC = [                     # construídas na secção 3 (nunca contêm lesões)
    "hora_sin", "hora_cos", "mes_sin", "mes_cos", "dia_semana_sin", "dia_semana_cos", "fim_de_semana", "lat", "lon",
    "n_condutores", "idade_media_condutores", "pct_condutores_masculinos", "idade_veiculo_media", *INVOLVEMENT_FLAGS]
DRIVER_CATEGORICAL = [
    "grupo_veiculo", "sexo", "Tipo Veiculo", "Tipo Serviço", "Licença Condução", "Acções Condutores",
    "Inf. Comp. a Acções e Manobras", "Tempo Condução Continuada", "Acessórios Condutores", "Inspecção Periódica",
    "Carga Lotação", "Pneus", "Seguros", "Teste Alcool", "Nomeoutrosfactores", "Certificado Adr", "Veiculo Especial", "Reboque"]
DRIVER_NUMERIC = ["idade_mid", "idade_veiculo"]
CLUSTER_CATEGORICAL = ["Natureza", "Tipos Vias", "Luminosidade", "Factores Atmosféricos", "Cond Aderência",
                       "Localizações", "Intersecção Vias", "Tipo Piso"]

# Variáveis que revelam o desfecho: nunca entram nos modelos
LEAKAGE = {"Teste Alcool": "a categoria «não submetido por lesão ou morte» revela o desfecho"}
FORBIDDEN = set(OUTCOME_COLUMNS) | {"lesao", "lesao_cod", "n_passageiros", "n_peoes", "ano", "coord_imputada", *LEAKAGE}

# Grupos de variáveis relacionadas que faltam em conjunto (simulação de perda em bloco)
MISSING_BLOCKS = {
    "Ambiente": ["Luminosidade", "Factores Atmosféricos", "Cond Aderência", "Tipo Piso"],
    "Via": ["Tipos Vias", "Localizações", "Intersecção Vias", "Traçado 1", "Traçado 2", "Marca Via", "vel_local"],
    "Veículos e condutores": ["idade_veiculo_media", "idade_media_condutores", "pct_condutores_masculinos",
                              "envolve_motociclo", "envolve_velocipede", "envolve_pesado"],
}


# ==================================================================================================
# 2. Limpeza
# ==================================================================================================
def to_number(series):
    """Texto com vírgula ou ponto decimal -> float (valores inválidos ficam NaN)."""
    return pd.to_numeric(series.astype("string").str.replace(",", ".", regex=False), errors="coerce").astype("float64")


def clean_labels(series, aliases=None):
    """Une variantes de maiúsculas/espaços no rótulo mais frequente e converte marcadores de ausência em NaN."""
    text = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    by_frequency = text.value_counts().index.to_series()
    canonical = by_frequency.groupby(by_frequency.str.casefold()).first()
    text = text.str.casefold().map(canonical)
    if aliases:
        text = text.replace(aliases)
    return text.mask(text.str.casefold().isin(MISSING_MARKERS))


def validate_tables(tables):
    """Verifica chaves completas, duplicados e pessoas sem acidente. Lança erro em vez de apagar registos."""
    accident_keys = pd.MultiIndex.from_frame(tables["acidentes"][KEY])
    rows = []
    for name, df in tables.items():
        is_accident_table = name == "acidentes"
        rows.append({
            "Tabela": name,
            "Registos": len(df),
            "Chaves incompletas": int(df[KEY].isna().any(axis=1).sum()),
            "Linhas duplicadas": int(pd.util.hash_pandas_object(df, index=False).duplicated().sum()),
            "Acidentes repetidos": int(df.duplicated(KEY).sum()) if is_accident_table else 0,
            "Pessoas sem acidente": 0 if is_accident_table else int((~pd.MultiIndex.from_frame(df[KEY]).isin(accident_keys)).sum())})
    report = pd.DataFrame(rows).set_index("Tabela")
    if report.drop(columns="Registos").to_numpy().any():
        raise ValueError(f"Problemas de integridade; inspeciona antes de continuar:\n{report}")
    return report


def classify_coordinates(lat, lon):
    """Classifica cada par de coordenadas e restitui o sinal da longitude quando é inequívoco.

    Devolve (estado, latitude utilizável, longitude utilizável).
    """
    def inside(box, longitude=lon):
        return lat.between(box[0], box[1]) & longitude.between(box[2], box[3])

    valid = inside(MAINLAND_BOX) | pd.concat([inside(box) for box in ISLAND_BOXES], axis=1).any(axis=1)
    sign_missing = inside(MAINLAND_BOX, -lon)       # longitude positiva que, com o sinal trocado, cai no continente

    state = pd.Series("Inválida", index=lat.index, dtype="object")
    state[lat.isna() | lon.isna()] = "Ausente"
    state[(lat == 0) & (lon == 0)] = "Zero (0, 0)"
    state[sign_missing] = "Longitude sem sinal"
    state[valid] = "Válida"

    usable = state.isin(["Válida", "Longitude sem sinal"])
    return state, lat.where(usable), lon.where(~sign_missing, -lon).where(usable)


def harmonise_victims(raw):
    """Junta as variantes anuais de cada indicador de vítimas e cria a classe de gravidade do acidente."""
    victims = pd.DataFrame(index=raw.index)
    for name, columns in VICTIM_COLUMNS.items():
        block = raw[[c for c in columns if c in raw]].apply(pd.to_numeric, errors="coerce")
        assert block.notna().sum(axis=1).max() <= 1, f"Mais de uma variante preenchida em {name}"
        victims[name] = block.bfill(axis=1).iloc[:, 0].astype("float64")

    known = victims.notna().all(axis=1)
    severity = np.select([victims.mortos > 0, victims.feridos_graves > 0, victims.feridos_ligeiros > 0],
                         ["Com mortos", "Com feridos graves", "Só feridos ligeiros"], default="Sem vítimas")
    classes = ["Só feridos ligeiros", "Com feridos graves", "Com mortos", "Sem vítimas"]
    victims["gravidade"] = pd.Categorical(severity, categories=classes, ordered=True)
    victims.loc[~known, "gravidade"] = np.nan
    victims["mortal"] = (victims.mortos > 0).where(known)
    victims["grave_ou_mortal"] = (victims.mortos + victims.feridos_graves > 0).where(known)
    return victims


def clean_accidents(raw):
    """Devolve (acidentes limpos, chaves das linhas excluídas). Uma linha por acidente."""
    stamp = pd.to_datetime(raw["Datahora"].astype("string").str.strip(), format="%Y:%m:%d %H:%M:%S", errors="coerce")
    misaligned = raw["Dia"].astype("string").eq("Arruamento").fillna(False) | stamp.isna()    # campos deslocados

    out = raw[KEY].copy()
    out["data_hora"] = stamp
    out["ano"], out["mes"], out["dia_semana"], out["hora"] = stamp.dt.year, stamp.dt.month, stamp.dt.dayofweek, stamp.dt.hour
    out["vel_local"] = to_number(raw["Velocidade local"])
    out["km"] = to_number(raw["Km"]).where(lambda s: s.between(KM_MIN, KM_MAX))
    out["estado_coord"], out["lat"], out["lon"] = classify_coordinates(to_number(raw["Latitude GPS"]), to_number(raw["Longitude GPS"]))
    out = out.join(harmonise_victims(raw))
    for column in [*ACCIDENT_CATEGORICAL, "Concelho"]:
        out[column] = clean_labels(raw[column], LABEL_ALIASES.get(column))

    # As regiões autónomas só existem em 2023-2024: ficam marcadas para ficarem fora da modelação
    out["regiao_autonoma"] = out["Distrito"].str.startswith("Ilha", na=False)
    return out[~misaligned].reset_index(drop=True), raw.loc[misaligned, KEY + ["Datahora"]]


def age_group(raw, infer_60_64=False):
    """Converte os indicadores 0/1 de grupo etário (nomes diferentes por ano) num único rótulo por pessoa.

    Nos condutores de 2010-2022 não existe indicador para 60-64: os registos sem nenhum indicador ativo são desse
    grupo, e `infer_60_64=True` atribui-lho. Devolve (grupo, foi_inferido).
    """
    indicators = raw.filter(regex=r"Gr\.Etario")
    labels = indicators.columns.str.extract(r"\(([^)]+)\)", expand=False)
    active = pd.DataFrame({g: indicators.loc[:, labels == g].fillna(0).sum(axis=1) for g in labels.unique()})
    no_indicator = active.sum(axis=1) == 0
    group = active.idxmax(axis=1).where(~no_indicator).replace({"Não Def.": np.nan})
    inferred = no_indicator & infer_60_64
    return pd.Categorical(group.mask(inferred, "60-64"), categories=AGE_ORDER, ordered=True), inferred.to_numpy()


def vehicle_family(category):
    """Agrupa as 17 categorias de veículo (a nomenclatura mudou em 2013) em cinco famílias estáveis."""
    text = category.astype("string").str.casefold()
    family = pd.Series(pd.NA, index=category.index, dtype="string")
    for name, pattern in VEHICLE_FAMILIES.items():
        family[text.str.contains(pattern, na=False)] = name
    return family


def clean_drivers(raw):
    """Um registo por condutor, com variáveis do condutor e do veículo harmonizadas."""
    group, inferred = age_group(raw, infer_60_64=True)
    vehicle_year = to_number(raw["Ano matricula"]).where(lambda s: s.between(VEHICLE_YEAR_MIN, raw["Year_File"]))

    out = raw[KEY].copy()
    out["lesao"] = pd.Categorical(clean_labels(raw["Lesões a 30 dias"]), categories=INJURY_ORDER, ordered=True)
    out["sexo"] = clean_labels(raw["Sexo"])
    out["grupo_etario"], out["idade_inferida"] = group, inferred
    out["idade_mid"] = pd.Series(group.astype("object")).map(AGE_MIDPOINT).astype("float64").to_numpy()
    out["grupo_veiculo"] = vehicle_family(raw["Categoria Veículos"])
    out["idade_veiculo"] = raw["Year_File"] - vehicle_year
    for column in DRIVER_CATEGORICAL:
        if column not in out:
            out[column] = clean_labels(raw[column])
    return out


# ==================================================================================================
# 3. Construção de variáveis
# ==================================================================================================
def add_time_features(accidents):
    """Hora, mês e dia da semana em forma cíclica (23h está perto das 0h) e indicador de fim de semana.

    O ano fica de fora: com a divisão temporal, o teste só contém anos que o treino nunca viu.
    """
    accidents = accidents.copy()
    for name, value, period in [("hora", accidents["hora"], 24), ("mes", accidents["mes"] - 1, 12),
                                ("dia_semana", accidents["dia_semana"], 7)]:
        accidents[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
        accidents[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
    accidents["fim_de_semana"] = (accidents["dia_semana"] >= 5).astype(float)
    return accidents


def involvement_features(drivers, passengers, pedestrians):
    """Resume, por acidente, quem esteve envolvido. Não usa lesões (evita leakage).

    As contagens de passageiros e peões ficam disponíveis para o rastreio de leakage, mas não são preditores.
    """
    people = drivers[KEY].assign(
        idade_media_condutores=drivers["idade_mid"],
        idade_veiculo=drivers["idade_veiculo"],
        pct_condutores_masculinos=(drivers["sexo"] == "Masculino").astype(float).where(drivers["sexo"].notna()) * 100,
        **{flag: drivers["grupo_veiculo"].eq(family).fillna(False) for flag, family in INVOLVEMENT_FLAGS.items()})
    per_accident = people.groupby(KEY).agg(
        n_condutores=("idade_media_condutores", "size"),
        idade_media_condutores=("idade_media_condutores", "mean"),
        pct_condutores_masculinos=("pct_condutores_masculinos", "mean"),
        idade_veiculo_media=("idade_veiculo", "mean"),
        **{flag: (flag, "max") for flag in INVOLVEMENT_FLAGS})
    counts = pd.DataFrame({"n_passageiros": passengers.groupby(KEY).size(), "n_peoes": pedestrians.groupby(KEY).size()})
    return per_accident.join(counts, how="outer").reset_index()     # «outer»: inclui acidentes sem condutor registado


# ==================================================================================================
# 4. Integração: divisão temporal e coordenadas
# ==================================================================================================
def add_involvement(accidents, involvement):
    """Junta as variáveis das pessoas aos acidentes (um para um) sem perder nem duplicar acidentes.

    Sem pessoas registadas, as contagens e os indicadores passam a 0 (zero é aqui um valor observável) e a idade, o
    sexo e a idade do veículo ficam em falta. `sem_registo_pessoas` assinala esses acidentes.
    """
    merged = accidents.merge(involvement, on=KEY, how="left", validate="one_to_one")
    counts = ["n_condutores", "n_passageiros", "n_peoes"]
    merged["sem_registo_pessoas"] = merged[counts].isna().all(axis=1)
    merged[counts] = merged[counts].fillna(0).astype(int)
    merged[list(INVOLVEMENT_FLAGS)] = merged[list(INVOLVEMENT_FLAGS)].fillna(False).astype(bool)
    assert len(merged) == len(accidents), "A junção alterou o número de acidentes"
    return merged


def assign_split(accidents, fraction=TRAIN_FRACTION):
    """Divide os acidentes por data. Devolve (conjunto de cada acidente, data de corte).

    Os primeiros `fraction` acidentes continentais, por ordem cronológica, formam o treino e os restantes o teste.
    As regiões autónomas ficam «fora do âmbito» (só existem em 2023-2024 e iriam apenas para o teste).
    """
    in_scope = ~accidents["regiao_autonoma"]
    cutoff = accidents.loc[in_scope, "data_hora"].sort_values().iloc[int(in_scope.sum() * fraction) - 1]
    split = np.where(accidents["data_hora"] <= cutoff, "treino", "teste")
    return pd.Series(np.where(in_scope, split, "fora do âmbito"), index=accidents.index), cutoff


def impute_coordinates(accidents, fit_mask):
    """Preenche lat/lon em falta com a mediana do concelho, do distrito ou do país (por esta ordem).

    As medianas são calculadas só com as linhas de `fit_mask` (o treino). O que foi imputado fica em `coord_imputada`.
    Não se usa uma única mediana nacional: criaria um ponto artificial muito denso que o DBSCAN trataria como cluster.
    """
    accidents = accidents.copy()
    known = accidents[fit_mask].dropna(subset=["lat", "lon"])
    accidents["coord_imputada"] = accidents["lat"].isna() | accidents["lon"].isna()
    for axis in ("lat", "lon"):
        for level in ("Concelho", "Distrito"):
            accidents[axis] = accidents[axis].fillna(accidents[level].map(known.groupby(level)[axis].median()))
        accidents[axis] = accidents[axis].fillna(known[axis].median())
    return accidents


# ==================================================================================================
# 5. Seleção de variáveis
# ==================================================================================================
def coverage_report(frame, columns, leakage=None):
    """% de valores informativos de cada variável no treino e no teste, e motivo de exclusão (se houver).

    Critérios por ordem: leakage, cobertura mínima nos dois períodos e deriva máxima entre treino e teste.
    """
    train, test = (frame.loc[frame["conjunto"] == s, columns].notna().mean() * 100 for s in ("treino", "teste"))
    report = pd.DataFrame({"treino": train, "teste": test})
    report["motivo"] = np.select(
        [report.index.isin(list(leakage or [])), report[["treino", "teste"]].min(axis=1) < MIN_COVERAGE,
         (report["treino"] - report["teste"]).abs() > MAX_DRIFT],
        ["leakage", f"cobertura < {MIN_COVERAGE}%", f"deriva > {MAX_DRIFT} p.p."], default="")
    report["mantida"] = report["motivo"] == ""
    return report


def cramers_v(x, y):
    """V de Cramér com correção de enviesamento (0 = independentes, 1 = associação perfeita)."""
    from scipy.stats import chi2_contingency

    table = pd.crosstab(x, y)
    n, (r, k) = table.to_numpy().sum(), table.shape
    if min(r, k) < 2:
        return np.nan
    phi2 = max(0.0, chi2_contingency(table, correction=False)[0] / n - (r - 1) * (k - 1) / (n - 1))
    r, k = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(r - 1, k - 1)))


# ==================================================================================================
# 6. Formatação: matrizes para os algoritmos
# ==================================================================================================
def model_frame(df, numeric, categorical):
    """Colunas do modelo com tipos aceites pelo scikit-learn (numéricas em float, categóricas com NaN clássico)."""
    categories = df[categorical].astype(object)
    return df[numeric].astype("float64").join(categories.where(df[categorical].notna(), np.nan))


def make_preprocessor(numeric, categorical):
    """Numéricas: mediana + normalização. Categóricas: «Não informado» + one-hot (categorias raras agrupadas).

    A saída é uma matriz esparsa. Deve ser ajustado (`fit`) apenas com o treino; categorias novas no teste são toleradas.
    """
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_steps = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Não informado"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_FREQUENCY))
    return ColumnTransformer([("num", numeric_steps, numeric), ("cat", categorical_steps, categorical)],
                             sparse_threshold=1.0, verbose_feature_names_out=False)


@dataclass
class Task:
    """Um conjunto de dados pronto para modelar: tabela legível, matrizes de treino/teste e pré-processador.

    As linhas de `frame` estão ordenadas por data; as de `X_train` e `X_test` seguem a mesma ordem.
    """
    name: str
    frame: pd.DataFrame
    numeric: list
    categorical: list
    preprocessor: ColumnTransformer
    X_train: sparse.csr_matrix
    X_test: sparse.csr_matrix
    target: str = None

    @property
    def train(self):
        return self.frame[self.frame["conjunto"] == "treino"]

    @property
    def test(self):
        return self.frame[self.frame["conjunto"] == "teste"]

    @property
    def y_train(self):
        return self.train[self.target]

    @property
    def y_test(self):
        return self.test[self.target]

    @property
    def X_all(self):
        return sparse.vstack([self.X_train, self.X_test], format="csr")

    @property
    def feature_names(self):
        return self.preprocessor.get_feature_names_out().tolist()

    def test_features(self):
        """Variáveis do teste antes de codificar: ponto de partida para simular perdas e voltar a transformar."""
        return model_frame(self.test, self.numeric, self.categorical)


def build_task(name, frame, numeric, categorical, target=None):
    """Ordena por data, ajusta o pré-processador só com o treino e transforma treino e teste.

    `frame` tem de ter `data_hora` e `conjunto` («treino» ou «teste»).
    """
    frame = frame.sort_values("data_hora", kind="stable").reset_index(drop=True)
    is_train = (frame["conjunto"] == "treino").to_numpy()
    features = model_frame(frame, numeric, categorical)
    preprocessor = make_preprocessor(numeric, categorical).fit(features[is_train])
    X_train = sparse.csr_matrix(preprocessor.transform(features[is_train]))
    X_test = sparse.csr_matrix(preprocessor.transform(features[~is_train]))
    return Task(name, frame, list(numeric), list(categorical), preprocessor, X_train, X_test, target)


def save_task(task, directory):
    """Guarda a tabela (Parquet), as matrizes (.npz), o pré-processador e a configuração em `directory/<nome>/`."""
    folder = Path(directory) / task.name
    folder.mkdir(parents=True, exist_ok=True)
    task.frame.to_parquet(folder / "dados.parquet", index=False, compression="zstd")
    sparse.save_npz(folder / "X_treino.npz", task.X_train)
    sparse.save_npz(folder / "X_teste.npz", task.X_test)
    joblib.dump(task.preprocessor, folder / "preprocessador.joblib", compress=3)
    config = {"target": task.target, "numeric": task.numeric, "categorical": task.categorical, "features": task.feature_names}
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder


def load_task(name, directory):
    """Lê uma tarefa guardada por `save_task` (usado na fase de Modeling)."""
    folder = Path(directory) / name
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return Task(name, pd.read_parquet(folder / "dados.parquet"), config["numeric"], config["categorical"],
                joblib.load(folder / "preprocessador.joblib"), sparse.load_npz(folder / "X_treino.npz").tocsr(),
                sparse.load_npz(folder / "X_teste.npz").tocsr(), config["target"])


# ==================================================================================================
# 7. Perda de informação simulada (aplicada na fase de Modeling às variáveis explicativas do teste)
# ==================================================================================================
def simulate_missingness(X, rate, groups=None, seed=RANDOM_STATE):
    """Oculta valores de X (cópia). Sem `groups`: cada célula com probabilidade `rate` (MCAR).

    Com `groups` (lista de listas de variáveis relacionadas): em cada linha sorteada (probabilidade `rate`) oculta
    um grupo inteiro de uma só vez, imitando perdas em que variáveis relacionadas faltam em conjunto.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        return X.mask(rng.random(X.shape) < rate)
    X = X.copy()
    for columns in groups:
        X.loc[rng.random(len(X)) < rate, columns] = np.nan
    return X
