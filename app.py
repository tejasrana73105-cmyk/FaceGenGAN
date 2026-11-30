
"""Face Generation Using GAN - Streamlit Application."""

import io
import zipfile
from datetime import datetime

import streamlit as st

from config.settings import (
    IMAGE_SIZE,
    DEFAULT_NUM_IMAGES,
    MAX_NUM_IMAGES,
    MIN_NUM_IMAGES,
    OUTPUT_DIR,
)

from src.model_loader import load_model
from src.generator import generate_faces
from src.utils import convert_batch_to_images, save_image


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Face Generation Using GAN",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 38px;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 30px;
        font-size: 16px;
    }

    .info-card {
        padding: 18px;
        border-radius: 12px;
        background-color: rgba(128,128,128,0.10);
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource(show_spinner=False)
def get_model():
    """Load and cache the PGAN model."""

    return load_model()


# ==================================================
# SESSION STATE
# ==================================================

if "generated_images" not in st.session_state:
    st.session_state.generated_images = []

if "generation_id" not in st.session_state:
    st.session_state.generation_id = None


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="main-title">'
    '🎭 Face Generation Using GAN'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="subtitle">
        Generate synthetic human faces using a
        pre-trained Progressive Growing GAN model.
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("⚙️ Generation Settings")

num_images = st.sidebar.slider(
    "Number of faces",
    min_value=MIN_NUM_IMAGES,
    max_value=MAX_NUM_IMAGES,
    value=DEFAULT_NUM_IMAGES,
)

seed = st.sidebar.number_input(
    "Random Seed",
    min_value=0,
    max_value=999999,
    value=42,
    step=1,
)

generate_button = st.sidebar.button(
    "✨ Generate Faces",
    use_container_width=True,
    type="primary",
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("**Architecture:** PGAN")
st.sidebar.write("**Dataset:** CelebA-HQ")
st.sidebar.write(f"**Resolution:** {IMAGE_SIZE} × {IMAGE_SIZE}")
st.sidebar.write("**Training:** Pre-trained")


# ==================================================
# LOAD MODEL
# ==================================================

try:
    with st.spinner(
        "Loading pre-trained PGAN model..."
    ):
        model, device = get_model()

    st.sidebar.success(
        f"Model loaded successfully: {device}"
    )

except Exception as error:

    st.error(
        f"Unable to load the pre-trained model: {error}"
    )

    st.info(
        "Check your internet connection and PyTorch "
        "installation. The first model download requires "
        "an internet connection."
    )

    st.stop()


# ==================================================
# MODEL INFORMATION
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="info-card">
            <h4>GAN Architecture</h4>
            <h3>PGAN</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="info-card">
            <h4>Image Resolution</h4>
            <h3>{IMAGE_SIZE} × {IMAGE_SIZE}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="info-card">
            <h4>Processing Device</h4>
            <h3>{str(device).upper()}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.divider()


# ==================================================
# FACE GENERATION
# ==================================================

if generate_button:

    try:
        with st.spinner(
            f"Generating {num_images} synthetic faces..."
        ):

            generated_tensors = generate_faces(
                model=model,
                num_images=num_images,
                seed=int(seed),
            )

            images = convert_batch_to_images(
                generated_tensors
            )

            generation_id = datetime.now().strftime(
                "%Y%m%d_%H%M%S"
            )

            # Save images locally
            for index, image in enumerate(
                images, start=1
            ):

                filename = (
                    f"face_{generation_id}_{index}.png"
                )

                save_image(
                    image,
                    OUTPUT_DIR / filename,
                )

            # Update session state
            st.session_state.generated_images = images
            st.session_state.generation_id = generation_id

        st.success(
            f"Successfully generated {len(images)} faces!"
        )

    except Exception as error:

        st.error(
            f"Face generation failed: {error}"
        )


# ==================================================
# GENERATED IMAGE GALLERY
# ==================================================

images = st.session_state.generated_images

if images:

    st.subheader("🖼️ Generated Faces")

    st.caption(
        f"Generation ID: {st.session_state.generation_id}"
    )

    columns_per_row = 4

    for start in range(
        0, len(images), columns_per_row
    ):

        columns = st.columns(columns_per_row)

        for offset, column in enumerate(columns):

            index = start + offset

            if index >= len(images):
                break

            image = images[index]

            with column:

                st.image(
                    image,
                    caption=f"Generated Face {index + 1}",
                    use_container_width=True,
                )

                image_buffer = io.BytesIO()

                image.save(
                    image_buffer,
                    format="PNG",
                )

                st.download_button(
                    label="⬇️ Download",
                    data=image_buffer.getvalue(),
                    file_name=f"generated_face_{index + 1}.png",
                    mime="image/png",
                    key=f"download_{index}",
                    use_container_width=True,
                )


    # ==================================================
    # DOWNLOAD ALL IMAGES
    # ==================================================

    st.divider()

    st.subheader("📦 Download Collection")

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zip_file:

        for index, image in enumerate(
            images, start=1
        ):

            image_buffer = io.BytesIO()

            image.save(
                image_buffer,
                format="PNG",
            )

            zip_file.writestr(
                f"generated_face_{index}.png",
                image_buffer.getvalue(),
            )

    st.download_button(
        label="⬇️ Download All Faces (ZIP)",
        data=zip_buffer.getvalue(),
        file_name="generated_faces.zip",
        mime="application/zip",
        use_container_width=True,
    )

else:

    st.info(
        "No faces generated yet. "
        "Configure your settings and click Generate Faces."
    )

    st.markdown(
        """
        ### How to use this application

        1. Wait for the pre-trained model to load.
        2. Select the number of faces.
        3. Enter a random seed.
        4. Click Generate Faces.
        5. View and download your generated images.
        """
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <p>Face Generation Using GAN</p>
        <p>Built with Python, PyTorch and Streamlit.</p>
        <p>All generated faces are synthetic.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
