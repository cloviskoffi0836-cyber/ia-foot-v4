import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
st.set_page_config(page_title="IA Foot V4", page_icon="IMG-20261223-WA0084.webp")
st.image("IMG-20261223-WA0084.webp", width=200)
st.title(" IA Foot V4")
st.write("Pronostic IA sur 5 championnats - 5256 matchs")

championnats = {
    'Premier League': 'E0',
    'Ligue 1': 'F1',
    'Liga': 'SP1',
    'Serie A': 'I1',
    'Bundesliga': 'D1'
}

@st.cache_data
def charger():
    tous = []
    equipes_par_ligue = {}
    for nom_ligue, code in championnats.items():
        dfs = []
        for saison in ['2324','2425','2526']:
            try:
                d = pd.read_csv(f"https://www.football-data.co.uk/mmz4281/{saison}/{code}.csv")
                dfs.append(d)
            except:
                pass
        df_ligue = pd.concat(dfs).dropna(subset=['HomeTeam','AwayTeam','FTHG','FTAG'])
        tous.append(df_ligue)
        dernier = dfs[-1].dropna(subset=['HomeTeam','AwayTeam'])
        equipes_par_ligue[nom_ligue] = sorted(list(set(dernier['HomeTeam']) | set(dernier['AwayTeam'])))
    df = pd.concat(tous).reset_index(drop=True)
    return df, equipes_par_ligue

with st.spinner("Chargement de l'IA..."):
    df2, equipes_par_ligue = charger()

    equipes_all = sorted(list(set(df2['HomeTeam']) | set(df2['AwayTeam'])))
    code_map = {e:i for i,e in enumerate(equipes_all)}
    df2['HomeCode'] = df2['HomeTeam'].map(code_map)
    df2['AwayCode'] = df2['AwayTeam'].map(code_map)

    moy_dom = df2.groupby('HomeTeam')['FTHG'].mean().to_dict()
    moy_ext = df2.groupby('AwayTeam')['FTAG'].mean().to_dict()
    moy_enc_dom = df2.groupby('HomeTeam')['FTAG'].mean().to_dict()
    moy_enc_ext = df2.groupby('AwayTeam')['FTHG'].mean().to_dict()
    df2['MoyDom'] = df2['HomeTeam'].map(moy_dom)
    df2['MoyExt'] = df2['AwayTeam'].map(moy_ext)
    df2['EncDom'] = df2['HomeTeam'].map(moy_enc_dom)
    df2['EncExt'] = df2['AwayTeam'].map(moy_enc_ext)

    forme_dom_list, forme_ext_list, historique = [], [], {}
    for i, row in df2.iterrows():
        dom, ext = row['HomeTeam'], row['AwayTeam']
        forme_dom_list.append(sum(historique.get(dom, [])[-5:]))
        forme_ext_list.append(sum(historique.get(ext, [])[-5:]))
        if row['FTHG'] > row['FTAG']: pts_dom, pts_ext = 3, 0
        elif row['FTHG'] < row['FTAG']: pts_dom, pts_ext = 0, 3
        else: pts_dom, pts_ext = 1, 1
        historique.setdefault(dom, []).append(pts_dom)
        historique.setdefault(ext, []).append(pts_ext)

    df2['FormeDom'] = forme_dom_list
    df2['FormeExt'] = forme_ext_list
    forme_actuelle = {e: sum(v[-5:]) for e, v in historique.items()}

    X = df2[['HomeCode','AwayCode','MoyDom','MoyExt','EncDom','EncExt','FormeDom','FormeExt']]
    model_dom = RandomForestRegressor()
    model_dom.fit(X, df2['FTHG'])
    model_ext = RandomForestRegressor()
    model_ext.fit(X, df2['FTAG'])

ligue = st.selectbox("Championnat", list(championnats.keys()))
equipes = equipes_par_ligue[ligue]
nom_dom = st.selectbox("Équipe à domicile", equipes)
nom_ext = st.selectbox("Équipe à l'extérieur", equipes, index=1 if len(equipes)>1 else 0)

if st.button("PRONOSTIQUER"):
    if nom_dom == nom_ext:
        st.warning("Choisis 2 équipes différentes !")
    else:
        match = [[code_map[nom_dom], code_map[nom_ext],
                  moy_dom.get(nom_dom,1.5), moy_ext.get(nom_ext,1.2),
                  moy_enc_dom.get(nom_dom,1.2), moy_enc_ext.get(nom_ext,1.5),
                  forme_actuelle.get(nom_dom,7), forme_actuelle.get(nom_ext,7)]]
        brut_d = model_dom.predict(match)[0]
        brut_e = model_ext.predict(match)[0]
        total = brut_d + brut_e
        st.subheader(f"⚽ {nom_dom} vs {nom_ext}")
        st.write(f"**Score prédit : {round(brut_d)} - {round(brut_e)}** ({brut_d:.2f} vs {brut_e:.2f})")
        st.write(f"Forme : {forme_actuelle.get(nom_dom,0)}/15 vs {forme_actuelle.get(nom_ext,0)}/15")
        st.write("Les 2 marquent :", "OUI ✅" if brut_d > 0.8 and brut_e > 0.8 else "NON ❌")
        st.write("+2.5 buts :", "OUI ✅" if total > 3.0 else "NON ❌", f"(total IA: {total:.2f})")
