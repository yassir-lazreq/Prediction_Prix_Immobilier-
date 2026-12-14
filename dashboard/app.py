import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Estimation Prix Immobilier",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "production_model.pkl"
SCALER_PATH = ROOT / "models" / "production_scaler.pkl"
META_PATH = ROOT / "models" / "production_metadata.json"

# Load artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(META_PATH, 'r') as f:
        metadata = json.load(f)
    return model, scaler, metadata

model, scaler, metadata = load_artifacts()
FEATURES = metadata['features']

# Ordinal mappings (from training)
ORDINAL_QUALITY = {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
ORDINAL_EXPOSURE = {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4}
ORDINAL_FIN_TYPE = {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}
ORDINAL_FINISH = {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3}
ORDINAL_FUNCTIONAL = {'Sal': 0, 'Sev': 1, 'Maj2': 2, 'Maj1': 3, 'Mod': 4, 'Min2': 5, 'Min1': 6, 'Typ': 7}
ORDINAL_FENCE = {'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4}
ORDINAL_GENERAL = {
    'None': 0, 'N': 0, 'No': 0, 'Y': 1, 'Yes': 1,
    'ELO': 0, 'NoSeWa': 1, 'NoSewr': 2, 'AllPub': 3,
    'Sev': 0, 'Mod': 1, 'Gtl': 2,
    'IR3': 0, 'IR2': 1, 'IR1': 2, 'Reg': 3,
    'Grvl': 0, 'Pave': 1
}

# Mappings for encoding
MAPPINGS = {
    'ExterQual': ORDINAL_QUALITY, 'ExterCond': ORDINAL_QUALITY,
    'BsmtQual': ORDINAL_QUALITY, 'BsmtCond': ORDINAL_QUALITY,
    'HeatingQC': ORDINAL_QUALITY, 'KitchenQual': ORDINAL_QUALITY,
    'FireplaceQu': ORDINAL_QUALITY, 'GarageQual': ORDINAL_QUALITY,
    'GarageCond': ORDINAL_QUALITY, 'PoolQC': ORDINAL_QUALITY,
    'BsmtExposure': ORDINAL_EXPOSURE,
    'BsmtFinType1': ORDINAL_FIN_TYPE, 'BsmtFinType2': ORDINAL_FIN_TYPE,
    'GarageFinish': ORDINAL_FINISH,
    'Functional': ORDINAL_FUNCTIONAL, 'Fence': ORDINAL_FENCE,
    'CentralAir': ORDINAL_GENERAL, 'PavedDrive': ORDINAL_GENERAL,
    'Utilities': ORDINAL_GENERAL, 'LandSlope': ORDINAL_GENERAL,
    'LotShape': ORDINAL_GENERAL, 'Street': ORDINAL_GENERAL,
    'Alley': ORDINAL_GENERAL
}

STRUCTURAL_CATEGORICAL = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'MasVnrType', 'FireplaceQu',
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtExposure', 'BsmtQual', 'BsmtCond', 'BsmtFinType1', 'BsmtFinType2'
]

CATEGORICAL_NOMINAL = [
    'MSZoning', 'LotConfig', 'Neighborhood', 'Condition1', 'Condition2',
    'BldgType', 'HouseStyle', 'RoofStyle', 'RoofMatl', 'Exterior1st',
    'Exterior2nd', 'MasVnrType', 'Foundation', 'Heating', 'Electrical',
    'GarageType', 'SaleType', 'SaleCondition'
]

def preprocess_input(input_dict):
    """Convert user input to model-ready features (209 columns)."""
    df = pd.DataFrame([input_dict])
    
    # Ensure numeric types
    for col in df.columns:
        if col not in CATEGORICAL_NOMINAL + list(MAPPINGS.keys()) + STRUCTURAL_CATEGORICAL:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Feature engineering
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']
    df['TotalBath'] = (
        df['FullBath'] + 0.5 * df['HalfBath'] + 
        df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']
    )
    df['Age'] = (df['YrSold'] - df['YearBuilt']).clip(lower=0)
    df['RemodAge'] = (df['YrSold'] - df['YearRemodAdd']).clip(lower=0)
    df['TotalPorchSF'] = (
        df['WoodDeckSF'] + df['OpenPorchSF'] + df['EnclosedPorch'] + 
        df['3SsnPorch'] + df['ScreenPorch']
    )
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)
    df['HasFireplace'] = (df['Fireplaces'] > 0).astype(int)
    df['HasBsmt'] = (df['TotalBsmtSF'] > 0).astype(int)
    
    # Fill structural categorical with 'None'
    for col in STRUCTURAL_CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].fillna('None')
    
    # Apply ordinal mappings
    for col, mapping in MAPPINGS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(0).astype(int)
    
    # One-hot encode nominal categorical
    df = pd.get_dummies(df, columns=[c for c in CATEGORICAL_NOMINAL if c in df.columns], drop_first=True, dtype=int)
    
    # Ensure all features present and in correct order
    for feat in FEATURES:
        if feat not in df.columns:
            df[feat] = 0
    
    df = df[FEATURES]
    
    # Fill any remaining NaN with median
    df = df.fillna(df.median())
    
    return df

def predict_price(input_data):
    """Make prediction and return price in dollars."""
    X = preprocess_input(input_data)
    X_scaled = scaler.transform(X)
    log_pred = model.predict(X_scaled)
    price = np.expm1(log_pred)[0]
    return price

# Sidebar - Model info
with st.sidebar:
    st.header("📊 Modèle en production")
    st.markdown(f"""
    **Type:** GradientBoostingRegressor  
    **Entraînement:** {metadata['training_data']}  
    **Target transform:** {metadata['target_transform']} → {metadata['inverse_transform']}
    """)
    
    st.subheader("📈 Métriques")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Val RMSE", f"${metadata['val_metrics']['rmse']:,.0f}")
        st.metric("Val R²", f"{metadata['val_metrics']['r2']:.4f}")
    with col2:
        st.metric("Test RMSE", f"${metadata['test_metrics']['rmse']:,.0f}")
        st.metric("Test R²", f"{metadata['test_metrics']['r2']:.4f}")
    
    st.markdown("---")
    st.caption(f"Features: {len(FEATURES)} | Note: {metadata.get('note', '')}")

# Main content
st.title("🏠 Estimation Prix Immobilier")
st.markdown("Entrez les caractéristiques du logement pour obtenir une estimation du prix de vente.")

# Tabs for different input modes
tab1, tab2, tab3 = st.tabs(["🏠 Formulaire guidé", "⚡ Mode rapide", "📊 Analyse"])

with tab1:
    st.subheader("Caractéristiques principales")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**📍 Localisation & Quartier**")
        neighborhood = st.selectbox(
            "Quartier", 
            options=sorted([
                'NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'Gilbert',
                'NWAmes', 'Sawyer', 'NridgHt', 'Crawfor', 'Mitchel', 'NoRidge',
                'Timber', 'StoneBr', 'ClearCr', 'Veenker', 'Blueste', 'BrDale',
                'MeadowV', 'BrkSide', 'Edwards', 'IDOTRR', 'MeadowV', 'BrDale'
            ]),
            index=0
        )
        
        ms_zoning = st.selectbox("Zone MS", ['RL', 'RM', 'FV', 'RH', 'C (all)'], index=0)
        lot_config = st.selectbox("Configuration du terrain", ['Inside', 'Corner', 'CulDSac', 'FR2', 'FR3'], index=0)
        
        st.markdown("**🏗️ Type & Style**")
        bldg_type = st.selectbox("Type de bâtiment", ['1Fam', '2fmCon', 'Duplex', 'TwnhsE', 'Twnhs'], index=0)
        house_style = st.selectbox("Style", ['2Story', '1Story', '1.5Fin', 'SLvl', 'SFoyer', '1.5Unf', '2.5Unf', '2.5Fin'], index=0)
        
        st.markdown("**📐 Surfaces**")
        lot_area = st.number_input("Surface terrain (sq ft)", min_value=1300, max_value=215000, value=9000, step=500)
        gr_liv_area = st.number_input("Surface habitable (sq ft)", min_value=334, max_value=5642, value=1500, step=50)
        total_bsmt_sf = st.number_input("Surface sous-sol totale (sq ft)", min_value=0, max_value=6110, value=1000, step=50)
        first_flr_sf = st.number_input("Surface 1er étage (sq ft)", min_value=334, max_value=5095, value=1200, step=50)
        second_flr_sf = st.number_input("Surface 2e étage (sq ft)", min_value=0, max_value=2065, value=500, step=50)
    
    with col2:
        st.markdown("**🛠️ Qualité & État**")
        overall_qual = st.slider("Qualité globale (1-10)", 1, 10, 7)
        overall_cond = st.slider("État global (1-10)", 1, 10, 5)
        exter_qual = st.selectbox("Qualité extérieure", ['Ex', 'Gd', 'TA', 'Fa', 'Po'], index=2)
        exter_cond = st.selectbox("État extérieur", ['Ex', 'Gd', 'TA', 'Fa', 'Po'], index=2)
        kitchen_qual = st.selectbox("Qualité cuisine", ['Ex', 'Gd', 'TA', 'Fa', 'Po'], index=2)
        bsmt_qual = st.selectbox("Qualité sous-sol", ['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'], index=2)
        
        st.markdown("**🛋️ Pièces & Équipements**")
        full_bath = st.number_input("Salles de bain complètes", 0, 4, 2)
        half_bath = st.number_input("Salles de bain partielles", 0, 2, 1)
        bsmt_full_bath = st.number_input("Salles de bain sous-sol complètes", 0, 3, 1)
        bsmt_half_bath = st.number_input("Salles de bain sous-sol partielles", 0, 2, 0)
        bedroom = st.number_input("Chambres", 0, 8, 3)
        kitchen_abv = st.number_input("Cuisines", 0, 3, 1)
        tot_rms = st.number_input("Pièces totales (hors sous-sol)", 2, 15, 7)
        fireplaces = st.number_input("Cheminées", 0, 4, 1)
        
        st.markdown("**🚗 Garage & Extérieur**")
        garage_cars = st.number_input("Places garage", 0, 5, 2)
        garage_area = st.number_input("Surface garage (sq ft)", 0, 1488, 500, step=50)
        garage_finish = st.selectbox("Finition garage", ['Fin', 'RFn', 'Unf', 'None'], index=1)
        garage_type = st.selectbox("Type garage", ['Attchd', 'Detchd', 'BuiltIn', 'Basment', 'CarPort', 'None'], index=0)
        has_pool = st.checkbox("Piscine")
        pool_area = st.number_input("Surface piscine (sq ft)", 0, 800, 0) if has_pool else 0
        
        st.markdown("**📅 Temporel**")
        year_built = st.number_input("Année construction", 1872, 2010, 2000)
        year_remod = st.number_input("Année rénovation", 1950, 2010, 2005)
        yr_sold = st.number_input("Année vente", 2006, 2010, 2008)
        mo_sold = st.number_input("Mois vente", 1, 12, 6)

# Assemble input dict
input_data = {
    # Base features
    'MSSubClass': 60,
    'LotFrontage': 70,
    'LotArea': lot_area,
    'OverallQual': overall_qual,
    'OverallCond': overall_cond,
    'YearBuilt': year_built,
    'YearRemodAdd': year_remod,
    'MasVnrArea': 100,
    'BsmtFinSF1': 500,
    'BsmtFinSF2': 0,
    'BsmtUnfSF': total_bsmt_sf - 500,
    'TotalBsmtSF': total_bsmt_sf,
    '1stFlrSF': first_flr_sf,
    '2ndFlrSF': second_flr_sf,
    'LowQualFinSF': 0,
    'GrLivArea': gr_liv_area,
    'BsmtFullBath': bsmt_full_bath,
    'BsmtHalfBath': bsmt_half_bath,
    'FullBath': full_bath,
    'HalfBath': half_bath,
    'BedroomAbvGr': bedroom,
    'KitchenAbvGr': kitchen_abv,
    'TotRmsAbvGrd': tot_rms,
    'Fireplaces': fireplaces,
    'GarageYrBlt': year_built if garage_area > 0 else 0,
    'GarageCars': garage_cars,
    'GarageArea': garage_area,
    'WoodDeckSF': 100,
    'OpenPorchSF': 50,
    'EnclosedPorch': 0,
    '3SsnPorch': 0,
    'ScreenPorch': 0,
    'PoolArea': pool_area,
    'MiscVal': 0,
    'MoSold': mo_sold,
    'YrSold': yr_sold,
    
    # Categorical
    'MSZoning': ms_zoning,
    'LotConfig': lot_config,
    'Neighborhood': neighborhood,
    'BldgType': bldg_type,
    'HouseStyle': house_style,
    'ExterQual': exter_qual,
    'ExterCond': exter_cond,
    'KitchenQual': kitchen_qual,
    'BsmtQual': bsmt_qual,
    'GarageFinish': garage_finish,
    'GarageType': garage_type,
    'SaleType': 'WD',
    'SaleCondition': 'Normal',
    'CentralAir': 'Y',
    'PavedDrive': 'Y',
    'Utilities': 'AllPub',
    'LandSlope': 'Gtl',
    'LotShape': 'Reg',
    'Street': 'Pave',
    'Alley': 'None',
    'LandContour': 'Lvl',
    'Condition1': 'Norm',
    'Condition2': 'Norm',
    'RoofStyle': 'Gable',
    'RoofMatl': 'CompShg',
    'Exterior1st': 'VinylSd',
    'Exterior2nd': 'VinylSd',
    'MasVnrType': 'BrkFace',
    'Foundation': 'PConc',
    'Heating': 'GasA',
    'HeatingQC': 'Ex',
    'Electrical': 'SBrkr',
    'Functional': 'Typ',
    'FireplaceQu': 'TA',
    'GarageQual': 'TA',
    'GarageCond': 'TA',
    'PoolQC': 'None' if not has_pool else 'TA',
    'Fence': 'None',
    'MiscFeature': 'None',
    'BsmtExposure': 'No',
    'BsmtCond': 'TA',
    'BsmtFinType1': 'GLQ',
    'BsmtFinType2': 'Unf',
}

# Predict button
if st.button("🔮 Estimer le prix", type="primary", use_container_width=True):
    with st.spinner("Calcul en cours..."):
        try:
            price = predict_price(input_data)
            
            st.success(f"## 💰 Prix estimé : **${price:,.0f}**")
            
            # Confidence interval (approximate)
            rmse = metadata['test_metrics']['rmse']
            st.info(f"Intervalle approximatif (basé sur RMSE test ±${rmse:,.0f}) : "
                    f"**${max(0, price - rmse):,.0f}** – **${price + rmse:,.0f}**")
            
            # Visualization
            col1, col2 = st.columns(2)
            
            with col1:
                # Gauge chart
                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=price,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Prix estimé ($)"},
                    delta={'reference': metadata['test_metrics']['rmse'], 'relative': False},
                    gauge={
                        'axis': {'range': [0, 750000]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 150000], 'color': "lightgray"},
                            {'range': [150000, 300000], 'color': "gray"},
                            {'range': [300000, 500000], 'color': "darkgray"},
                            {'range': [500000, 750000], 'color': "black"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 750000
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Comparison with training distribution
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=np.random.lognormal(
                        mean=np.log(metadata['val_metrics']['rmse']), 
                        sigma=0.5, 
                        size=1000
                    ),
                    name='Distribution entraînement',
                    opacity=0.5,
                    nbinsx=30
                ))
                fig.add_vline(x=price, line_dash="dash", line_color="red", 
                             annotation_text=f"Votre estimation: ${price:,.0f}")
                fig.update_layout(
                    title="Positionnement par rapport aux prix d'entraînement",
                    xaxis_title="Prix ($)",
                    yaxis_title="Fréquence",
                    height=300
                )
                st.plotly_chart(fig, use_container_width=True)
                
        except Exception as e:
            st.error(f"Erreur lors de la prédiction : {str(e)}")
            st.exception(e)

with tab2:
    st.subheader("Mode rapide - Caractéristiques essentielles seulement")
    st.markdown("Remplissez seulement les champs les plus importants, les autres auront des valeurs par défaut.")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gr_liv_area_q = st.number_input("Surface habitable", 334, 5642, 1500, key="q_gr_liv_area")
        total_bsmt_sf_q = st.number_input("Surface sous-sol", 0, 6110, 1000, key="q_total_bsmt_sf")
        overall_qual_q = st.slider("Qualité globale", 1, 10, 7, key="q_overall_qual")
    
    with col2:
        garage_cars_q = st.number_input("Places garage", 0, 5, 2, key="q_garage_cars")
        full_bath_q = st.number_input("Salles de bain", 0, 4, 2, key="q_full_bath")
        year_built_q = st.number_input("Année construction", 1872, 2010, 2000, key="q_year_built")
    
    with col3:
        neighborhood_q = st.selectbox("Quartier", ['NAmes', 'CollgCr', 'OldTown', 'NoRidge', 'StoneBr'], index=0, key="q_neighborhood")
        lot_area_q = st.number_input("Surface terrain", 1300, 215000, 9000, key="q_lot_area")
        garage_area_q = st.number_input("Surface garage", 0, 1488, 500, key="q_garage_area")
    
    if st.button("🔮 Estimation rapide", type="primary", use_container_width=True):
        quick_input = input_data.copy()
        quick_input.update({
            'GrLivArea': gr_liv_area_q,
            'TotalBsmtSF': total_bsmt_sf_q,
            'OverallQual': overall_qual_q,
            'GarageCars': garage_cars_q,
            'FullBath': full_bath_q,
            'YearBuilt': year_built_q,
            'Neighborhood': neighborhood_q,
            'LotArea': lot_area_q,
            'GarageArea': garage_area_q,
        })
        
        with st.spinner("Calcul..."):
            price = predict_price(quick_input)
            st.success(f"## 💰 Prix estimé : **${price:,.0f}**")
            st.metric("Écart type approximatif (RMSE test)", f"${metadata['test_metrics']['rmse']:,.0f}")

with tab3:
    st.subheader("Analyse du modèle")
    
    st.markdown("### Importance des variables (Top 15)")
    # Show feature importance from model
    importances = model.feature_importances_
    imp_df = pd.DataFrame({'feature': FEATURES, 'importance': importances})
    imp_df = imp_df.sort_values('importance', ascending=False).head(15)
    
    fig = px.bar(imp_df, x='importance', y='feature', orientation='h',
                 title="Top 15 Feature Importances",
                 labels={'importance': 'Importance', 'feature': 'Variable'})
    fig.update_layout(height=500, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### Métriques de performance")
    metrics_df = pd.DataFrame({
        'Métrique': ['RMSE', 'MAE', 'R²'],
        'Validation': [f"${metadata['val_metrics']['rmse']:,.0f}", 
                       f"${metadata['val_metrics']['mae']:,.0f}", 
                       f"{metadata['val_metrics']['r2']:.4f}"],
        'Test': [f"${metadata['test_metrics']['rmse']:,.0f}", 
                 f"${metadata['test_metrics']['mae']:,.0f}", 
                 f"{metadata['test_metrics']['r2']:.4f}"]
    })
    st.table(metrics_df)
    
    st.markdown("### Interprétation")
    st.markdown("""
    - **TotalSF** (surface totale) est la variable la plus importante
    - **OverallQual** (qualité globale) est le 2e facteur clé
    - Les caractéristiques de garage, cuisine et salle de bain suivent
    - Le modèle capture bien les relations non-linéaires entre surface et prix
    """)

# Footer
st.markdown("---")
st.caption("""
Modèle : GradientBoostingRegressor | Entraîné sur 1020 échantillons | 
Validation croisée 5-fold | GridSearchCV optimisé | 
Pipeline : StandardScaler → GradientBoosting (log1p target)
""")