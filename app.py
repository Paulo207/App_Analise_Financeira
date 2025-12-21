import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ========================
# Configurações globais
# ========================
sns.set(style="whitegrid")
st.set_page_config(page_title="Análise Exploratória e Financeira", layout="wide")


# ========================
# Normalização Arrow-safe
# ========================
def normalizar_tipos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in df.columns:
        # Normaliza valores "nulos" textuais
        df[col] = df[col].replace(
            ["nan", "NaN", "None", "", None],
            np.nan
        )

        # Tenta converter para numérico
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            df[col] = df[col].astype(str)

    # Converte inteiros nulos (Int64) para float
    for col in df.select_dtypes(include=["Int64"]).columns:
        df[col] = df[col].astype(float)

    return df


def dataframe_arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Garante que o DataFrame é exibível pelo Streamlit/Arrow."""
    df = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype(str)
    return df


# ========================
# Detecção automática de colunas financeiras
# ========================
def detectar_colunas_financeiras(df: pd.DataFrame):
    palavras_chave = [
        "valor", "preço", "preco", "custo",
        "receita", "total", "mensal", "anual",
        "faturamento", "pagamento", "r$", "taxa"
    ]

    candidatos = []
    for col in df.select_dtypes(include=[np.number]).columns:
        nome = col.lower()
        if any(p in nome for p in palavras_chave):
            candidatos.append(col)

    return candidatos


# ========================
# App principal
# ========================
def main():
    st.title("📊 Análise Exploratória e Financeira de CSV")
    st.markdown("Upload de qualquer CSV com análises automáticas e indicadores financeiros.")

    # ========================
    # Upload
    # ========================
    st.sidebar.header("1️⃣ Upload do CSV")

    arquivo = st.sidebar.file_uploader("Selecione um arquivo CSV", type=["csv"])

    if arquivo is None:
        st.info("⬅️ Faça o upload de um arquivo CSV para iniciar.")
        return

    sep = st.sidebar.selectbox("Separador", [",", ";", "|", "\t"])
    encoding = st.sidebar.selectbox("Encoding", ["utf-8", "latin-1", "iso-8859-1"])

    try:
        df = pd.read_csv(arquivo, sep=sep, encoding=encoding)
    except Exception as e:
        st.error(f"Erro ao ler o arquivo: {e}")
        return

    df = normalizar_tipos(df)

    # ========================
    # Pré-visualização
    # ========================
    st.subheader("🔍 Pré-visualização")
    st.write(f"Linhas: {df.shape[0]} | Colunas: {df.shape[1]}")
    st.dataframe(dataframe_arrow_safe(df.head()), use_container_width=True)

    # ========================
    # Informações básicas
    # ========================
    st.subheader("ℹ️ Informações do Dataset")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Tipos de dados**")
        st.write(df.dtypes.astype(str))

    with c2:
        st.markdown("**Valores nulos (%)**")
        st.write((df.isna().mean() * 100).round(2))

    # ========================
    # Seleção de colunas
    # ========================
    st.sidebar.header("2️⃣ Seleção de colunas")

    colunas = df.columns.tolist()
    colunas_sel = st.sidebar.multiselect("Colunas a analisar", colunas, default=colunas)
    if not colunas_sel:
        st.warning("Selecione ao menos uma coluna.")
        return

    df = df[colunas_sel]

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    # ========================
    # Filtros
    # ========================
    st.sidebar.header("3️⃣ Filtros")
    df_filtrado = df.copy()

    # Filtros categóricos
    for col in cat_cols:
        valores = df_filtrado[col].dropna().astype(str).unique().tolist()
        if 0 < len(valores) <= 50:
            sel = st.sidebar.multiselect(col, sorted(valores), default=sorted(valores))
            df_filtrado = df_filtrado[df_filtrado[col].astype(str).isin(sel)]

    # Filtros numéricos
    for col in num_cols:
        serie = df_filtrado[col].dropna()
        if serie.empty:
            continue
        min_v, max_v = float(serie.min()), float(serie.max())
        if min_v < max_v:
            intervalo = st.sidebar.slider(col, min_v, max_v, (min_v, max_v))
            df_filtrado = df_filtrado[df_filtrado[col].between(*intervalo)]

    st.subheader("📑 Dados Filtrados")
    st.write(f"Linhas: {df_filtrado.shape[0]}")
    st.dataframe(dataframe_arrow_safe(df_filtrado.head()), use_container_width=True)

    # Atualiza tipos depois dos filtros
    num_cols_f = df_filtrado.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols_f = [c for c in df_filtrado.columns if c not in num_cols_f]

    # ========================
    # Indicadores Financeiros
    # ========================
    colunas_fin = detectar_colunas_financeiras(df_filtrado)

    if colunas_fin:
        st.subheader("💰 Indicadores Financeiros Automáticos")

        col_fin = st.selectbox("Coluna financeira", colunas_fin)
        serie = df_filtrado[col_fin].dropna().astype(float)

        if not serie.empty:
            total = serie.sum()
            media = serie.mean()
            mediana = serie.median()
            minimo = serie.min()
            maximo = serie.max()
            desvio = serie.std()
            cv = (desvio / media * 100) if media != 0 else 0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total", f"R$ {total:,.2f}")
            m2.metric("Média", f"R$ {media:,.2f}")
            m3.metric("Máximo", f"R$ {maximo:,.2f}")
            m4.metric("Mínimo", f"R$ {minimo:,.2f}")

            m5, m6, m7, m8 = st.columns(4)
            m5.metric("Mediana", f"R$ {mediana:,.2f}")
            m6.metric("Desvio Padrão", f"R$ {desvio:,.2f}")
            m7.metric("Coef. Variação", f"{cv:.2f}%")
            m8.metric("Registros", len(serie))

            st.markdown("### 🏆 Top 5 Valores")
            top5 = df_filtrado.sort_values(col_fin, ascending=False).head(5)
            st.dataframe(dataframe_arrow_safe(top5[[col_fin]]), use_container_width=True)

            st.markdown("### 📊 Distribuição da coluna financeira")
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(serie, kde=True, ax=ax)
            ax.set_xlabel(col_fin)
            st.pyplot(fig)
    else:
        st.info("Nenhuma coluna financeira detectada automaticamente (nome da coluna não parece financeiro).")

    # ========================
    # Correlação
    # ========================
    if len(num_cols_f) >= 2:
        st.subheader("🔗 Correlação Numérica")
        corr = df_filtrado[num_cols_f].corr()
        if corr.isna().all().all():
            st.info("Não há dados numéricos suficientes para calcular a correlação.")
        else:
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            st.pyplot(fig)

    # ========================
    # Exportação
    # ========================
    st.subheader("⬇️ Exportar Dados Filtrados")
    csv = df_filtrado.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Baixar CSV filtrado",
        data=csv,
        file_name="dados_filtrados.csv",
        mime="text/csv"
    )


if __name__ == "__main__":
    main()
