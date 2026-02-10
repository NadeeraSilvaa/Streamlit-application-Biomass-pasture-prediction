"""
CSIRO Image2Biomass Prediction - Web Application
Streamlit app for predicting pasture biomass from images.
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Page configuration
st.set_page_config(
    page_title="Pasture Biomass Predictor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        padding: 1.5rem;
        color: white;
        text-align: center;
        margin: 0.5rem;
    }
    .result-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .result-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
</style>
""", unsafe_allow_html=True)


# Configuration
class CFG:
    IMG_SIZE = 224  # Must match training (increased for accuracy)
    NUM_TARGETS = 5
    NUM_FEATURES = 5  # Must match training (tabular features used)
    TARGET_NAMES = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    TARGET_DESCRIPTIONS = {
        'Dry_Green_g': 'Dry green vegetation (excluding clover)',
        'Dry_Dead_g': 'Dry dead material',
        'Dry_Clover_g': 'Dry clover biomass',
        'GDM_g': 'Green dry matter',
        'Dry_Total_g': 'Total dry biomass'
    }
    TARGET_WEIGHTS = {
        'Dry_Green_g': 0.1,
        'Dry_Dead_g': 0.1,
        'Dry_Clover_g': 0.1,
        'GDM_g': 0.2,
        'Dry_Total_g': 0.5
    }
    # Target scaling parameters (from training - verified)
    # These are the actual values from the successful training run
    TARGET_MEANS = np.array([26.62472241, 12.04454762, 6.64969216, 33.27441373, 45.31809664])
    TARGET_STDS = np.array([25.40123219, 12.40200694, 12.11776096, 24.93582157, 27.9840146])
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolutional block with residual connection"""
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()
        
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()
        
    def forward(self, x):
        identity = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + F.adaptive_avg_pool2d(identity, x.shape[-2:]))
        x = self.pool(x)
        return x


class SimpleCNN(nn.Module):
    """Enhanced CNN with residual connections - must match training architecture"""
    
    def __init__(self, num_features=0, num_targets=5):
        super().__init__()
        
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        
        # Feature extraction blocks
        self.block1 = ConvBlock(32, 64)
        self.block2 = ConvBlock(64, 128)
        self.block3 = ConvBlock(128, 256)
        self.block4 = ConvBlock(256, 512)
        self.block5 = ConvBlock(512, 512, pool=False)
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Tabular features
        self.use_tabular = num_features > 0
        cnn_out = 512
        
        if self.use_tabular:
            self.tab_net = nn.Sequential(
                nn.Linear(num_features, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 32),
                nn.ReLU()
            )
            head_in = cnn_out + 32
        else:
            head_in = cnn_out
        
        # Prediction head
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(head_in, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_targets)
        )
    
    def forward(self, image, features=None):
        x = self.stem(image)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.global_pool(x).flatten(1)
        
        if self.use_tabular and features is not None:
            tab = self.tab_net(features)
            x = torch.cat([x, tab], dim=1)
        
        return self.head(x)


def get_transforms():
    """Get inference transforms - must match training"""
    return A.Compose([
        A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


@st.cache_resource
def load_model(model_path):
    """Load trained model from path"""
    # Model was trained with 5 tabular features
    model = SimpleCNN(num_features=CFG.NUM_FEATURES, num_targets=CFG.NUM_TARGETS)
    
    if os.path.exists(model_path):
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            model.load_state_dict(state_dict)
            model.eval()
            return model, True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return model, False
    
    return model, False


def predict(model, image, target_means, target_stds):
    """Run prediction on a single image"""
    transform = get_transforms()
    
    # Convert PIL image to numpy array
    img_array = np.array(image)
    
    # Apply transforms
    augmented = transform(image=img_array)
    img_tensor = augmented['image'].unsqueeze(0)
    
    # Create dummy tabular features (zeros) since we only have image
    # Model was trained with 5 tabular features
    dummy_features = torch.zeros(1, CFG.NUM_FEATURES)
    
    # Run inference
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor.to(CFG.DEVICE), dummy_features.to(CFG.DEVICE))
        predictions_scaled = outputs.cpu().numpy()[0]
    
    # Inverse transform: convert from scaled to original units
    predictions = predictions_scaled * target_stds + target_means
    
    # Ensure non-negative predictions
    predictions = np.clip(predictions, 0, None)
    
    return predictions


def display_predictions(predictions, show_details=True):
    """Display prediction results with visualizations"""
    
    # Create results dataframe
    results = []
    for i, target in enumerate(CFG.TARGET_NAMES):
        results.append({
            'Component': target.replace('_g', '').replace('_', ' '),
            'Predicted (g)': round(predictions[i], 2),
            'Description': CFG.TARGET_DESCRIPTIONS[target],
            'Weight': CFG.TARGET_WEIGHTS[target]
        })
    
    results_df = pd.DataFrame(results)
    
    # Display main metrics in columns
    st.subheader("Predicted Biomass Components")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    cols = [col1, col2, col3, col4, col5]
    colors = ['🌿', '🍂', '🍀', '🌱', '📊']
    
    for i, (col, target) in enumerate(zip(cols, CFG.TARGET_NAMES)):
        with col:
            label = target.replace('_g', '').replace('_', ' ')
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); 
                        border-radius: 10px; padding: 1rem; text-align: center; color: white;'>
                <div style='font-size: 2rem;'>{colors[i]}</div>
                <div style='font-size: 1.5rem; font-weight: bold;'>{predictions[i]:.1f} g</div>
                <div style='font-size: 0.8rem; opacity: 0.9;'>{label}</div>
            </div>
            """, unsafe_allow_html=True)
    
    if show_details:
        st.markdown("---")
        
        col_chart, col_table = st.columns([2, 1])
        
        with col_chart:
            st.subheader("Biomass Distribution")
            
            try:
                import plotly.express as px
                
                fig = px.bar(
                    results_df,
                    x='Component',
                    y='Predicted (g)',
                    color='Predicted (g)',
                    color_continuous_scale='Greens',
                    title='Predicted Biomass by Component'
                )
                fig.update_layout(
                    showlegend=False,
                    xaxis_title="",
                    yaxis_title="Biomass (grams)",
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.bar_chart(results_df.set_index('Component')['Predicted (g)'])
        
        with col_table:
            st.subheader("Details")
            st.dataframe(
                results_df[['Component', 'Predicted (g)', 'Weight']],
                hide_index=True,
                use_container_width=True
            )
            
            # Show total
            st.metric("Total Biomass", f"{predictions[4]:.1f} g")


def main():
    # Header
    st.markdown('<p class="main-header">🌿 Pasture Biomass Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Predict biomass components from pasture images using deep learning</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection
        model_path = st.text_input(
            "Model Path",
            value="models/model_fold0.pth",
            help="Path to the trained model weights file (.pth)"
        )
        
        st.markdown("---")
        
        # Target scaling parameters (can be adjusted)
        st.header("📊 Scaling Parameters")
        st.caption("These should match your training data statistics")
        
        use_custom_scaling = st.checkbox("Use custom scaling", value=False)
        
        if use_custom_scaling:
            target_means = []
            target_stds = []
            for i, name in enumerate(CFG.TARGET_NAMES):
                col1, col2 = st.columns(2)
                with col1:
                    mean = st.number_input(f"{name} mean", value=float(CFG.TARGET_MEANS[i]), key=f"mean_{i}")
                    target_means.append(mean)
                with col2:
                    std = st.number_input(f"{name} std", value=float(CFG.TARGET_STDS[i]), key=f"std_{i}")
                    target_stds.append(std)
            target_means = np.array(target_means)
            target_stds = np.array(target_stds)
        else:
            target_means = CFG.TARGET_MEANS
            target_stds = CFG.TARGET_STDS
        
        st.markdown("---")
        
        show_details = st.checkbox("Show detailed results", value=True)
        
        st.markdown("---")
        st.header("ℹ️ About")
        st.markdown("""
        This app predicts **5 biomass components** from pasture images:
        
        - 🌿 **Dry Green**: Green vegetation
        - 🍂 **Dry Dead**: Dead material
        - 🍀 **Dry Clover**: Clover biomass
        - 🌱 **GDM**: Green dry matter
        - 📊 **Dry Total**: Total biomass
        
        **Model**: SimpleCNN trained from scratch on CSIRO dataset
        """)
        
        st.markdown("---")
        st.header("📱 Model Info")
        st.markdown(f"""
        - **Architecture**: Enhanced CNN with Residuals
        - **Image Input**: {CFG.IMG_SIZE}x{CFG.IMG_SIZE}
        - **Tabular Features**: {CFG.NUM_FEATURES}
        - **Parameters**: 9.76M
        - **CV R²**: 0.6807
        - **Device**: {CFG.DEVICE}
        """)
        
        st.caption("Note: Tabular features (NDVI, height, etc.) are set to 0 in app mode. For best accuracy, these features would be provided.")
    
    # Main content
    col_upload, col_preview = st.columns([1, 1])
    
    with col_upload:
        st.subheader("📤 Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose a pasture image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a JPG or PNG image of pasture/grassland"
        )
        
        # Demo mode
        use_demo = st.checkbox("🎮 Use demo mode (no model required)")
    
    with col_preview:
        st.subheader("🖼️ Image Preview")
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image", use_container_width=True)
        elif use_demo:
            # Create a realistic-looking demo green image
            np.random.seed(42)
            demo_img = np.zeros((256, 256, 3), dtype=np.uint8)
            # Green grass colors
            demo_img[:, :, 0] = np.random.randint(30, 80, (256, 256))  # R
            demo_img[:, :, 1] = np.random.randint(80, 160, (256, 256))  # G
            demo_img[:, :, 2] = np.random.randint(20, 60, (256, 256))  # B
            image = Image.fromarray(demo_img)
            st.image(image, caption="Demo Image (Simulated Pasture)", use_container_width=True)
        else:
            st.info("👆 Upload an image to get started")
            image = None
    
    # Prediction section
    st.markdown("---")
    
    if image is not None:
        predict_btn = st.button("🔮 Predict Biomass", type="primary", use_container_width=True)
        
        if predict_btn:
            with st.spinner("🔄 Analyzing image..."):
                if use_demo:
                    # Generate realistic demo predictions
                    predictions = np.array([28.5, 14.2, 7.8, 35.6, 86.1])
                    st.success("✅ Demo prediction complete!")
                else:
                    # Load model and predict
                    model, loaded = load_model(model_path)
                    
                    if not loaded:
                        st.warning(f"⚠️ Model not found at '{model_path}'")
                        st.info("💡 Download model weights from Kaggle and place in the models/ folder")
                        st.info("Using demo predictions instead...")
                        predictions = np.array([28.5, 14.2, 7.8, 35.6, 86.1])
                    else:
                        predictions = predict(model, image, target_means, target_stds)
                        st.success("✅ Prediction complete!")
                
                # Display results
                display_predictions(predictions, show_details)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #888; font-size: 0.9rem;'>
        CSIRO Image2Biomass Competition | Built with Streamlit and PyTorch<br>
        <small>ICBT CIS6005 Computational Intelligence Project</small>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
