import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

# ========================
# Configurações globais
# ========================
st.set_page_config(
    page_title="Análise Exploratória e Financeira Avançada",
    layout="wide",
    initial_sidebar_state="expanded"
)

plot_template = "seaborn"

# ========================
# Carregamento de dados com cache
# ========================
@st.cache_data(show_spinner="Carregando dados...")
def load_data(file, sep=",", encoding="utf-8"):
    try:
        if file.name.endswith((".xlsx", ".xls")):
            return pd.read_excel(file)
        else:
            return pd.read_csv(file, sep=sep, encoding=encoding, low_memory=False)
    except Exception as e:
        st.error(f"Erro ao ler o arquivo: {e}")
        return None

# ========================
# Normalização segura de tipos
# ========================
def normalizar_tipos_seguro(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        series = df[col].replace(["", "nan", "NaN", "None", None], np.nan)
        try:
            converted = pd.to_numeric(series, errors="coerce")
            if converted.notna().any():
                df[col] = converted
            else:
                df[col] = series.astype(str)
        except:
            df[col] = series.astype(str)
    
    for col in df.select_dtypes(include=["int64", "float64", "Int64", "Float64"]).columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    df = df.dropna(how="all", axis=1)
    return df

# ========================
# Detecção de colunas financeiras
# ========================
def detectar_colunas_financeiras(df: pd.DataFrame):
    palavras_chave = ["valor", "preço", "preco", "custo", "total", "mensal", "anual", "faturamento", "receita"]
    return [
        col for col in df.select_dtypes(include=["float64", "int64"]).columns
        if any(palavra in col.lower() for palavra in palavras_chave)
    ]

# ========================
# App principal
# ========================
def main():
    st.title("📊 Análise Exploratória e Financeira Avançada")
    st.markdown("Upload de **CSV ou Excel** → análises seguras e gráficos interativos.")

    st.sidebar.header("1️⃣ Upload do Arquivo")
    arquivo = st.sidebar.file_uploader("Selecione um arquivo", type=["csv", "xlsx", "xls"])

    if arquivo is None:
        st.info("⬅️ Faça o upload para começar.")
        st.stop()

    sep = st.sidebar.selectbox("Separador (CSV)", [",", ";", "|", "\t"])
    encoding = st.sidebar.selectbox("Encoding", ["utf-8", "latin-1", "iso-8859-1", "cp1252"])

    df_raw = load_data(arquivo, sep, encoding)
    if df_raw is None:
        st.stop()

    with st.spinner("Normalizando dados..."):
        df = normalizar_tipos_seguro(df_raw)

    st.success(f"✅ {df.shape[0]:,} linhas × {df.shape[1]} colunas")

    st.sidebar.header("2️⃣ Seleção de Colunas")
    colunas_selecionadas = st.sidebar.multiselect("Colunas", df.columns, default=df.columns.tolist())
    df = df[colunas_selecionadas]

    st.sidebar.header("3️⃣ Filtros")
    with st.sidebar.form("filtros"):
        df_filtrado = df.copy()
        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()

        for col in cat_cols:
            uniques = sorted(df_filtrado[col].dropna().astype(str).unique())
            if 1 < len(uniques) <= 50:
                sel = st.multiselect(col, uniques, default=uniques)
                df_filtrado = df_filtrado[df_filtrado[col].astype(str).isin(sel)]

        for col in num_cols:
            min_v, max_v = df_filtrado[col].min(), df_filtrado[col].max()
            if pd.notna(min_v) and pd.notna(max_v) and min_v != max_v:
                intervalo = st.slider(col, float(min_v), float(max_v), (float(min_v), float(max_v)))
                df_filtrado = df_filtrado[df_filtrado[col].between(*intervalo)]

        st.form_submit_button("Aplicar")

    st.subheader("🔍 Dados Filtrados")
    st.dataframe(df_filtrado.head(200), width="stretch")

    st.subheader("ℹ️ Informações")
    c1, c2 = st.columns(2)
    with c1: st.write("**Tipos**", df_filtrado.dtypes)
    with c2: st.write("**Nulos (%)**", (df_filtrado.isna().mean() * 100).round(2))

    colunas_financeiras = detectar_colunas_financeiras(df_filtrado)
    if colunas_financeiras:
        st.subheader("💰 Análise Financeira")
        col_principal = st.selectbox("Coluna financeira", colunas_financeiras)
        valores = df_filtrado[col_principal].dropna()

        if not valores.empty:
            total = valores.sum()
            media = valores.mean()
            mediana = valores.median()

            cols = st.columns(4)
            cols[0].metric("Total", f"R$ {total:,.2f}")
            cols[1].metric("Média", f"R$ {media:,.2f}")
            cols[2].metric("Mediana", f"R$ {mediana:,.2f}")
            cols[3].metric("Registros", len(valores))

            top10 = df_filtrado.nlargest(10, col_principal)
            st.markdown("### 🏆 Top 10")
            st.dataframe(top10, width="stretch")

            t1, t2, t3 = st.tabs(["🍕 Pizza", "📊 Barra", "🌳 Treemap"])
            with t1:
                fig = px.pie(top10, values=col_principal, names=top10.index, template=plot_template)
                st.plotly_chart(fig)
            with t2:
                fig = px.bar(top10, x=col_principal, y=top10.index, orientation="h", template=plot_template)
                st.plotly_chart(fig)
            with t3:
                fig = px.treemap(top10, path=[top10.index], values=col_principal, template=plot_template)
                st.plotly_chart(fig)

    if num_cols:
        st.subheader("📈 Exploração Visual")
        tabs = st.tabs(["Histograma", "Box Plot", "Dispersão", "Correlação"])

        with tabs[0]:
            col = st.selectbox("Variável", num_cols, key="h")
            fig = px.histogram(df_filtrado, x=col, template=plot_template)
            st.plotly_chart(fig)

        with tabs[1]:
            col = st.selectbox("Variável", num_cols, key="b")
            fig = px.box(df_filtrado, y=col, template=plot_template)
            st.plotly_chart(fig)

        with tabs[2]:
            if len(num_cols) >= 2:
                x = st.selectbox("X", num_cols, key="sx")
                y = st.selectbox("Y", num_cols, index=1, key="sy")
                fig = px.scatter(df_filtrado, x=x, y=y, template=plot_template)
                st.plotly_chart(fig)

        with tabs[3]:
            if len(num_cols) >= 2:
                corr = df_filtrado[num_cols].corr()
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", template=plot_template)
                st.plotly_chart(fig)

    st.subheader("⬇️ Exportar")
    csv = df_filtrado.to_csv(index=False, encoding="utf-8-sig").encode()
    st.download_button("Baixar CSV", data=csv, file_name="dados_filtrados.csv", mime="text/csv")

if __name__ == "__main__":
    main()
