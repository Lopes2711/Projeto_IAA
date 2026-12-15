"""Preparação de dados do projeto ANSR — fase 3 do CRISP-DM (Data Preparation).

O módulo está organizado pelas tarefas da fase:

    3.2 Limpeza      validate_tables, clean_accidents, clean_drivers
    3.3 Construção   add_time_features, involvement_features
    3.5 Formatação   assign_split, fit_geo_centroids, impute_coordinates,
                     model_frame, make_preprocessor, simulate_missingness

(A integração, tarefa 3.4, é feita no notebook com `merge` validado.)

Duas regras atravessam tudo:

1. Os dados originais nunca são alterados; problemas de integridade fazem o
   código falhar em vez de apagar registos em silêncio.
2. A limpeza e a construção de variáveis são determinísticas; tudo o que
   aprende parâmetros com os dados (centroides, imputação, categorias,
   normalização) é ajustado apenas com o conjunto de treino.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
KEY = ["Year_File", "Id. Acidente"]  # um acidente é único dentro de cada ficheiro anual
RANDOM_STATE = 42
TRAIN_FRACTION = 0.70                # divisão temporal exigida pelo enunciado
MIN_CATEGORY_FREQUENCY = 0.002       # categorias com < 0,2% dos registos são agrupadas no one-hot

# Rótulos que significam «sem informação» e passam a valor em falta
MISSING_MARKERS = {"", "na", "n/a", "null", "none", "nan", "s/d", "sem dados", "-", "nd", "n/d",
                   "não definido", "nao definido", "desconhecido", "ignorado", "ignorada",
                   "sem informação", "sem informacao"}

# Cada indicador de vítimas muda de nome consoante o ano; em cada linha só uma variante está preenchida
VICTIM_COLUMNS = {
    "mortos": ["Num. Mortos a 30 dias", "VM 30 dias", "VM a 30 dias", "Num. Mortos a 30 dias SUM"],
    "feridos_graves": ["Num. Feridos graves a 30 dias", "FG a 30 dias", "Num. Feridos graves a 30 dias SUM"],
    "feridos_ligeiros": ["Num. Feridos ligeiros a 30 dias", "FL a 30 dias", "Num. Feridos ligeiros a 30 dias SUM"],
}
OUTCOME_COLUMNS = ["mortos", "feridos_graves", "feridos_ligeiros", "gravidade", "grave_ou_mortal"]

# Correções manuais de rótulos: gralhas e mudanças de nomenclatura de 2024
LABEL_ALIASES = {
    "Luminosidade": {"Pleno dia": "Em pleno dia", "Sol escandeante": "Sol encandeante"},
    "Entidades Fiscalizadoras": {"GNR": "Guarda Nacional Republicana", "PSP": "Polícia de Segurança Pública", "8.5": np.nan},
    "Marca Via": {"Com marcas - separadores de sentido de trânsito": "Com marcas - separadoras de sentido de trânsito",
                  "Com marcas - separadores de sentido e de vias de trânsito":
                      "Com marcas - separadoras de sentido e de vias de trânsito"},
    "Características Tecnicas1": {"Autoestrada com separador": "Auto-estrada", "Outra via com separador": "Outra via"},
    "Sinais": {"Não aplicável": np.nan},  # até 2023 «sem sinal» era vazio (≈ 47%); em 2024 passa a «Não aplicável»
}

# Colunas categóricas mantidas na tabela de acidentes. As restantes ou são
# redundantes com a datahora (Dia, Mês, Hora, Dia da Semana) ou são localização
# livre com cardinalidade elevada (Freguesia, arruamentos, códigos de via),
# representada por Distrito/Concelho e pelas coordenadas.
ACCIDENT_CATEGORY_COLUMNS = [
    "Entidades Fiscalizadoras", "Características Tecnicas1", "Cond Aderência", "Distrito", "Concelho",
    "Tipos Vias", "Estado Conservação", "Factores Atmosféricos", "Reg Circulação1", "Intersecção Vias",
    "Localizações", "Luminosidade", "Marca Via", "Natureza", "Obras Arte", "Obstáculos", "Sentidos",
    "Sinais", "Sinais Luminosos", "Tipo Piso", "Traçado 1", "Traçado 2", "Traçado 3", "Traçado 4",
    "Via Trânsito", "Desc. Esquema",
]

# Colunas categóricas do condutor e do veículo mantidas na tabela de condutores
DRIVER_CATEGORY_COLUMNS = [
    "Tipo Veiculo", "Tipo Serviço", "Licença Condução", "Acções Condutores", "Inf. Comp. a Acções e Manobras",
    "Tempo Condução Continuada", "Acessórios Condutores", "Inspecção Periódica", "Carga Lotação", "Pneus",
    "Seguros", "Teste Alcool", "Nomeoutrosfactores", "Certificado Adr", "Veiculo Especial", "Reboque",
]

INJURY_ORDER = ["Ileso", "Ferido leve", "Ferido grave", "Morto"]
SEVERITY_ORDER = ["Só feridos ligeiros", "Com feridos graves", "Com mortos", "Sem vítimas"]
AGE_ORDER = ["<=5", "6-9", "10-14", "15-17", "18-20", "21-24", "25-29", "30-34", "35-39", "40-44", "45-49",
             "50-54", "55-59", "60-64", "65-69", "70-74", ">=75"]
AGE_MIDPOINT = dict(zip(AGE_ORDER, [3, 7.5, 12, 16, 19, 22.5, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 80]))

# As 17 categorias de veículo (a nomenclatura mudou em 2013) agrupadas em cinco famílias estáveis
VEHICLE_FAMILIES = {"Ligeiro": "ligeiro", "Pesado": "pesado",
                    "Motociclo/ciclomotor": "motociclo|ciclomotor|quadriciclo|triciclo",
                    "Velocípede": "velocípede", "Outro": "agrícola|industrial|carris|animal"}
INVOLVEMENT_FLAGS = {"envolve_motociclo": "Motociclo/ciclomotor", "envolve_velocipede": "Velocípede",
                     "envolve_pesado": "Pesado"}

# Caixas geográficas (lat_min, lat_max, lon_min, lon_max) e limites de plausibilidade (DU 4.3 e 4.4)
MAINLAND_BOX = (36.8, 42.2, -9.7, -6.0)
ISLAND_BOXES = [(32.3, 33.3, -17.4, -16.2), (36.9, 39.8, -31.4, -24.9)]
KM_MIN, KM_MAX, VEHICLE_YEAR_MIN = 0.1, 750, 1930


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------
def to_number(series):
    """Texto com vírgula ou ponto decimal → float; os valores inválidos ficam NaN."""
    text = series.astype("string").str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").astype("float64")


def is_text(series):
    return pd.api.types.is_string_dtype(series.dtype) or series.dtype == object


def clean_labels(series, aliases=None):
    """Uniformiza os rótulos de uma variável categórica.

    1. Remove espaços extra e adota, para cada rótulo que difere apenas em
       maiúsculas, a grafia mais frequente;
    2. aplica as correções manuais de `aliases` (gralhas e nomenclatura de 2024);
    3. converte os marcadores de ausência («s/d», «desconhecido», ...) em NaN.
    """
    text = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    labels = text.value_counts().index.to_series()                  # por frequência decrescente
    canonical = labels.groupby(labels.str.casefold()).first()       # grafia mais frequente de cada grupo
    result = text.str.casefold().map(canonical).replace(aliases or {})
    return result.mask(result.str.casefold().isin(MISSING_MARKERS))


def cramers_v(x, y):
    """V de Cramér com correção de enviesamento (0 = independentes, 1 = associação perfeita)."""
    table = pd.crosstab(x, y)
    n, (r, k) = table.to_numpy().sum(), table.shape
    if min(r, k) < 2:
        return np.nan
    phi2 = max(0.0, chi2_contingency(table, correction=False)[0] / n - (r - 1) * (k - 1) / (n - 1))
    r, k = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(r - 1, k - 1)))


def coverage_by_period(frame, columns, periods):
    """% de valores preenchidos de cada variável em cada período (`periods`: nome → máscara de linhas)."""
    return pd.DataFrame({name: frame.loc[mask, columns].notna().mean() * 100
                         for name, mask in periods.items()})


# ---------------------------------------------------------------------------
# 3.2 Limpeza
# ---------------------------------------------------------------------------
def validate_tables(tables):
    """Verifica a integridade das quatro tabelas antes da limpeza.

    Lança erro se houver chaves incompletas, linhas duplicadas, acidentes
    repetidos ou pessoas sem acidente correspondente: problemas de estrutura
    corrigem-se na origem, não apagando registos em silêncio.
    """
    accident_keys = pd.MultiIndex.from_frame(tables["acidentes"][KEY])
    rows = []
    for name, df in tables.items():
        orphans = 0 if name == "acidentes" else int((~pd.MultiIndex.from_frame(df[KEY]).isin(accident_keys)).sum())
        rows.append({"Tabela": name, "Registos": len(df),
                     "Chaves incompletas": int(df[KEY].isna().any(axis=1).sum()),
                     "Linhas duplicadas": int(df.duplicated().sum()),
                     "Acidentes repetidos": int(df.duplicated(KEY).sum()) if name == "acidentes" else 0,
                     "Pessoas sem acidente": orphans})
    report = pd.DataFrame(rows).set_index("Tabela")
    if report.drop(columns="Registos").to_numpy().any():
        raise ValueError(f"Problemas de integridade; inspecionar antes de continuar:\n{report}")
    return report


def _inside_box(lat, lon, box):
    return lat.between(box[0], box[1]) & lon.between(box[2], box[3])


def classify_coordinates(lat, lon):
    """Classifica cada par de coordenadas GPS (DU 4.3). Devolve (estado, lat, lon).

    - «Válida»: cai dentro de Portugal continental ou das ilhas;
    - «Longitude sem sinal»: a longitude positiva, com o sinal trocado, cai no
      continente — o sinal é corrigido;
    - «Zero (0, 0)», «Ausente» ou «Inválida»: lat/lon ficam a NaN; a imputação
      é feita mais tarde, apenas com o treino.
    """
    valid = _inside_box(lat, lon, MAINLAND_BOX)
    for box in ISLAND_BOXES:
        valid |= _inside_box(lat, lon, box)
    sign_missing = _inside_box(lat, -lon, MAINLAND_BOX)

    state = pd.Series("Inválida", index=lat.index, dtype="object")
    state[lat.isna() | lon.isna()] = "Ausente"
    state[(lat == 0) & (lon == 0)] = "Zero (0, 0)"
    state[sign_missing] = "Longitude sem sinal"
    state[valid] = "Válida"

    usable = state.isin(["Válida", "Longitude sem sinal"])
    lat, lon = lat.where(usable), lon.where(~sign_missing, -lon).where(usable)
    return state, lat, lon


def harmonise_victims(raw):
    """Junta as variantes anuais dos indicadores de vítimas e deriva a gravidade.

    O nome das colunas muda com o ano e, em cada linha, só uma variante está
    preenchida (verificado abaixo). Devolve as três contagens, a `gravidade`
    (ordenada) e `grave_ou_mortal`; as linhas sem informação ficam todas a NaN.
    """
    victims = pd.DataFrame(index=raw.index)
    for name, variants in VICTIM_COLUMNS.items():
        columns = [c for c in variants if c in raw.columns]
        if not columns:
            victims[name] = np.nan
            continue
        block = raw[columns].apply(pd.to_numeric, errors="coerce")
        assert block.notna().sum(axis=1).max() <= 1, f"Mais de uma variante preenchida em {name}"
        victims[name] = block.max(axis=1).astype("float64")   # NaN quando nenhuma variante existe

    known = victims.notna().all(axis=1)
    severity = np.select([victims["mortos"] > 0, victims["feridos_graves"] > 0, victims["feridos_ligeiros"] > 0],
                         ["Com mortos", "Com feridos graves", "Só feridos ligeiros"], default="Sem vítimas")
    victims["gravidade"] = pd.Categorical(severity, categories=SEVERITY_ORDER, ordered=True)
    victims.loc[~known, "gravidade"] = np.nan
    victims["grave_ou_mortal"] = ((victims["mortos"] + victims["feridos_graves"]) > 0).where(known)
    return victims


def age_group(df, infer_60_64=False):
    """Converte os indicadores 0/1 de grupo etário num único rótulo por pessoa.

    As colunas «... Gr.Etario(<grupo>)» (com e sem «SUM», nomes diferentes por
    ano e por tabela) marcam o grupo da pessoa; o indicador «Não Def.» não
    conta como informação. Nos condutores de 2010-2022 o grupo 60-64 não tem
    coluna própria (DU 2.1): os registos sem nenhum indicador ativo pertencem
    a esse grupo e `infer_60_64=True` atribui-lho.

    Devolve (grupo etário ordenado, indicador de grupo inferido).
    """
    indicators = df.filter(regex=r"Gr\.Etario")
    group = pd.Series(pd.NA, index=df.index, dtype="string")
    any_indicator = pd.Series(False, index=df.index)
    for label in [*AGE_ORDER, "Não Def."]:
        columns = [c for c in indicators.columns if f"({label})" in c]
        if not columns:
            continue
        active = indicators[columns].fillna(0).sum(axis=1) > 0
        any_indicator |= active
        if label != "Não Def.":
            group[active] = label

    inferred = (~any_indicator) & infer_60_64
    group = group.mask(inferred, "60-64")
    ordered = pd.Categorical(group, categories=AGE_ORDER, ordered=True)
    return ordered, inferred.to_numpy()


def vehicle_family(category):
    """Agrupa as 17 categorias de veículo em cinco famílias estáveis."""
    text = category.astype("string").str.casefold()
    family = pd.Series(pd.NA, index=category.index, dtype="string")
    for name, pattern in VEHICLE_FAMILIES.items():
        family[text.str.contains(pattern, na=False)] = name
    return family


def clean_accidents(raw):
    """Limpa a tabela de acidentes (uma linha por acidente).

    Devolve (tabela limpa, linhas excluídas). As linhas com campos deslocados
    (`Dia` == «Arruamento») ou sem data interpretável são excluídas e
    devolvidas para inspeção.
    """
    stamp = pd.to_datetime(raw["Datahora"].astype("string").str.strip(),
                           format="%Y:%m:%d %H:%M:%S", errors="coerce")
    excluded = raw["Dia"].astype("string").eq("Arruamento") | stamp.isna()

    acc = raw[KEY].copy()
    acc["data_hora"] = stamp
    acc["ano"], acc["mes"], acc["dia_semana"], acc["hora"] = (
        stamp.dt.year, stamp.dt.month, stamp.dt.dayofweek, stamp.dt.hour)
    acc["vel_local"] = to_number(raw["Velocidade local"])
    acc["vel_geral"] = to_number(raw["Velocidade geral"])
    acc["km"] = to_number(raw["Km"]).where(lambda s: s.between(KM_MIN, KM_MAX))
    acc["estado_coord"], acc["lat"], acc["lon"] = classify_coordinates(
        to_number(raw["Latitude GPS"]), to_number(raw["Longitude GPS"]))
    acc = acc.join(harmonise_victims(raw))
    for column in ACCIDENT_CATEGORY_COLUMNS:
        acc[column] = clean_labels(raw[column], LABEL_ALIASES.get(column))
    acc["regiao_autonoma"] = acc["Distrito"].str.startswith("Ilha", na=False)
    return acc[~excluded].reset_index(drop=True), raw.loc[excluded, KEY + ["Datahora"]]


def clean_drivers(raw):
    """Limpa a tabela de condutores (um registo por condutor).

    Harmoniza a lesão, o sexo, o grupo etário (com a recuperação do 60-64), a
    família do veículo e as restantes variáveis categóricas do condutor e do
    veículo.
    """
    group, inferred = age_group(raw, infer_60_64=True)
    out = raw[KEY].copy()
    out["lesao"] = pd.Categorical(clean_labels(raw["Lesões a 30 dias"]), categories=INJURY_ORDER, ordered=True)
    out["sexo"] = clean_labels(raw["Sexo"])
    out["grupo_etario"], out["idade_inferida"] = group, inferred
    out["idade_mid"] = out["grupo_etario"].astype("string").map(AGE_MIDPOINT).astype("float64")
    out["grupo_veiculo"] = vehicle_family(raw["Categoria Veículos"])
    vehicle_year = to_number(raw["Ano matricula"])
    out["idade_veiculo"] = raw["Year_File"] - vehicle_year.where(
        vehicle_year.between(VEHICLE_YEAR_MIN, raw["Year_File"]))
    for column in DRIVER_CATEGORY_COLUMNS:
        out[column] = clean_labels(raw[column])
    return out


# ---------------------------------------------------------------------------
# 3.3 Construção de variáveis
# ---------------------------------------------------------------------------
def add_time_features(accidents):
    """Hora, mês e dia da semana em forma cíclica (23h está perto das 0h) e indicador de fim de semana.

    O ano fica de fora: com a divisão temporal, o teste só contém anos que o
    treino nunca viu.
    """
    accidents = accidents.copy()
    cycles = [("hora", accidents["hora"], 24),
              ("mes", accidents["mes"] - 1, 12),
              ("dia_semana", accidents["dia_semana"], 7)]
    for name, values, period in cycles:
        accidents[f"{name}_sin"] = np.sin(2 * np.pi * values / period)
        accidents[f"{name}_cos"] = np.cos(2 * np.pi * values / period)
    accidents["fim_de_semana"] = (accidents["dia_semana"] >= 5).astype(float)
    return accidents


def involvement_features(drivers, passengers, pedestrians):
    """Resume, por acidente, quem esteve envolvido — sem usar lesões (evita leakage).

    Agrega os condutores por acidente (número, idade média, % de homens, idade
    média do veículo e presença de cada família de veículo) e junta as
    contagens de passageiros e peões. Acidentes sem condutores registados
    ficam com contagens a zero e idades em falta; condutores sem categoria de
    veículo não contam para as presenças (sem evidência de envolvimento).
    Devolve uma linha por acidente com pelo menos uma pessoa registada.
    """
    per_driver = drivers[KEY].copy()
    per_driver["idade"] = drivers["idade_mid"]
    per_driver["idade_veiculo"] = drivers["idade_veiculo"]
    per_driver["masculino"] = (drivers["sexo"] == "Masculino").astype(float).where(
        drivers["sexo"].notna()) * 100
    for flag, family in INVOLVEMENT_FLAGS.items():
        per_driver[flag] = (drivers["grupo_veiculo"] == family).fillna(False)

    by_accident = per_driver.groupby(KEY).agg(
        n_condutores=("idade", "size"),
        idade_media_condutores=("idade", "mean"),
        pct_condutores_masculinos=("masculino", "mean"),
        idade_veiculo_media=("idade_veiculo", "mean"),
        envolve_motociclo=("envolve_motociclo", "max"),
        envolve_velocipede=("envolve_velocipede", "max"),
        envolve_pesado=("envolve_pesado", "max"),
    ).reset_index()

    # contagens de passageiros e peões; inclui acidentes sem condutor registado
    everyone = pd.concat([drivers[KEY], passengers[KEY], pedestrians[KEY]]).drop_duplicates()
    counts = pd.DataFrame({"n_passageiros": passengers.groupby(KEY).size(),
                           "n_peoes": pedestrians.groupby(KEY).size()}).reset_index()
    out = by_accident.merge(everyone, on=KEY, how="outer").merge(counts, on=KEY, how="left")

    for column in ["n_condutores", "n_passageiros", "n_peoes"]:
        out[column] = out[column].fillna(0).astype(int)
    for flag in INVOLVEMENT_FLAGS:
        out[flag] = out[flag].astype("boolean").fillna(False).astype(bool)
    return out.sort_values(KEY).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3.5 Formatação: âmbito, divisão temporal e coordenadas
# ---------------------------------------------------------------------------
def assign_split(accidents, fraction=TRAIN_FRACTION):
    """Divide os acidentes por data: os primeiros `fraction`, por ordem
    cronológica, formam o treino; os restantes, o teste (exigência do enunciado).

    As regiões autónomas só existem em 2023-2024 e ficariam todas no teste:
    saem do âmbito da modelação (ficam na tabela limpa, marcadas como
    «fora do âmbito»). Devolve (conjunto de cada acidente, data de corte).
    """
    in_scope = ~accidents["regiao_autonoma"]
    cutoff = accidents.loc[in_scope, "data_hora"].sort_values().iloc[int(in_scope.sum() * fraction) - 1]
    split = np.where(accidents["data_hora"] <= cutoff, "treino", "teste")
    split = np.where(in_scope, split, "fora do âmbito")
    return pd.Series(split, index=accidents.index), cutoff


def fit_geo_centroids(train):
    """Mediana das coordenadas por concelho, por distrito e global — só com o treino."""
    valid = train.dropna(subset=["lat", "lon"])
    return {"Concelho": valid.groupby("Concelho")[["lat", "lon"]].median(),
            "Distrito": valid.groupby("Distrito")[["lat", "lon"]].median(),
            "global": valid[["lat", "lon"]].median()}


def impute_coordinates(accidents, centroids):
    """Preenche as coordenadas em falta: pelo concelho, depois pelo distrito,
    por fim pelo centro do país. O que foi imputado fica assinalado em
    `coord_imputada` (não é usado como preditor: indica o período, não o acidente).
    """
    accidents = accidents.copy()
    accidents["coord_imputada"] = accidents["lat"].isna() | accidents["lon"].isna()
    for axis in ["lat", "lon"]:
        accidents[axis] = accidents[axis].fillna(accidents["Concelho"].map(centroids["Concelho"][axis]))
        accidents[axis] = accidents[axis].fillna(accidents["Distrito"].map(centroids["Distrito"][axis]))
        accidents[axis] = accidents[axis].fillna(centroids["global"][axis])
    return accidents


# ---------------------------------------------------------------------------
# 3.5 Formatação: pré-processamento e tarefas supervisionadas
# ---------------------------------------------------------------------------
def model_frame(frame, numeric, categorical, mask=None):
    """Colunas do modelo com tipos aceites pelo scikit-learn: numéricas em
    float e categóricas em objeto, com np.nan nos valores em falta.

    Com `mask`, devolve apenas as linhas indicadas.
    """
    if mask is not None:
        frame = frame.loc[mask, numeric + categorical]
    categories = frame[categorical].astype(object).where(frame[categorical].notna(), np.nan)
    return frame[numeric].astype("float64").join(categories)


def make_preprocessor(numeric, categorical, min_frequency=MIN_CATEGORY_FREQUENCY):
    """Pré-processador comum às experiências.

    Numéricas: imputação pela mediana e normalização. Categóricas: valor
    «Não informado» e one-hot, com as categorias raras agrupadas e as
    desconhecidas no teste toleradas. A saída é sempre esparsa (o one-hot
    domina) e o ajuste (fit) faz-se apenas com o treino.
    """
    numeric_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_steps = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Não informado"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency))
    return ColumnTransformer([("numéricas", numeric_steps, numeric),
                              ("categóricas", categorical_steps, categorical)],
                             sparse_threshold=1.0, verbose_feature_names_out=False)


def build_task(frame, numeric, categorical):
    """Ajusta o pré-processador de uma tarefa supervisionada apenas com o treino.

    `frame` tem de ter `conjunto` («treino»/«teste») e estar ordenado por
    data, com o treino a terminar antes de o teste começar. Devolve
    (pré-processador, X de treino, X de teste); o target fica no frame.
    """
    is_train = frame["conjunto"] == "treino"
    X_train = model_frame(frame, numeric, categorical, is_train)
    preprocessor = make_preprocessor(numeric, categorical).fit(X_train)
    X_test = model_frame(frame, numeric, categorical, ~is_train)
    return preprocessor, preprocessor.transform(X_train), preprocessor.transform(X_test)


def simulate_missingness(X, rate, groups=None, seed=RANDOM_STATE):
    """Oculta valores de X (cópia) para simular perda de dados (pergunta 8).

    Sem `groups`, cada célula desaparece com probabilidade `rate` (MCAR). Com
    `groups` (listas de variáveis relacionadas), numa fração `rate` das linhas
    oculta-se um grupo inteiro de uma só vez — imita a situação real em que
    variáveis relacionadas faltam em conjunto.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        return X.mask(rng.random(X.shape) < rate)
    X = X.copy()
    for columns in groups:
        X.loc[rng.random(len(X)) < rate, columns] = np.nan
    return X
