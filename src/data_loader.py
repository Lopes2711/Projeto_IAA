from pathlib import Path
import pandas as pd
import re
import unicodedata

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

def normalize_name(name):
    name = unicodedata.normalize("NFKD", str(name))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", name.lower())


def normalize_id(value):
    if pd.isna(value):
        return pd.NA

    if isinstance(value, (int, float)):
        if float(value).is_integer():
            return str(int(value))

    return str(value).strip()


def detect_header(excel, sheet, max_rows=20):
    sample = pd.read_excel(
        excel,
        sheet_name=sheet,
        header=None,
        nrows=max_rows
    )

    ancoras = {
        "idacidente",
        "iddoacidente",
        "identificadoracidente"
    }

    for index, row in sample.iterrows():
        values = {normalize_name(value) for value in row.dropna()}
        if values & ancoras:
            return index

    raise ValueError(f"Não foi possível identificar o cabeçalho "f"na folha '{sheet}'.")


def identify_table(sheet_name):
    name = normalize_name(sheet_name)

    if "cond" in name:
        return "condutores"
    elif "passag" in name or "psg" in name:
        return "passageiros"
    elif "peao" in name or name.endswith("peoes"):
        return "peoes"
    elif "acident" in name or "acv" in name:
        return "acidentes"

    return None

def load_datasets():
    data = {
        "acidentes": [],
        "condutores": [],
        "passageiros": [],
        "peoes": []
    }

    files = sorted(RAW_DIR.glob("ISCTE_20*"))
    for file in files:
        year = int(re.search(r"20\d{2}", file.name).group())
        excel = pd.ExcelFile(file, engine="calamine")

        for sheet in excel.sheet_names:
            table_type = identify_table(sheet)
            if table_type is None:
                continue

            header = detect_header(excel, sheet)
            df = pd.read_excel(excel, sheet_name=sheet, header=header)

            df = df.dropna(axis=1, how="all")
            df = df.dropna(how="all")
            df["Year_File"] = year

            data[table_type].append(df)

        excel.close()

    datasets = {
        tipo: pd.concat(tabelas, ignore_index=True, sort=False)
        for tipo, tabelas in data.items()
        if tabelas
    }

    for df in datasets.values():
        if "Id. Acidente" in df.columns:
            df["Id. Acidente"] = (
                df["Id. Acidente"]
                .apply(normalize_id)
                .astype("string")
            )

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for tipo, df in datasets.items():

        df = df.copy()

        for coluna in df.columns:

            # Identificadores devem ser tratados como texto
            if normalize_name(coluna) == "idacidente":
                df[coluna] = (
                    df[coluna]
                    .apply(normalize_id)
                    .astype("string")
                )

            # Corrigir outras colunas com tipos misturados
            elif df[coluna].dtype == "object":

                tipos = df[coluna].dropna().map(type).nunique()

                if tipos > 1:
                    df[coluna] = df[coluna].astype("string")

        datasets[tipo] = df

        caminho = PROCESSED_DIR / f"{tipo}.parquet"
        df.to_parquet(caminho, index=False)

        print(f"Guardado: {caminho}")

    return datasets

def read_datasets():
    return {
        tipo: pd.read_parquet(PROCESSED_DIR / f"{tipo}.parquet")
        for tipo in ["acidentes", "condutores", "passageiros", "peoes"]
    }

