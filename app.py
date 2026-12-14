
import streamlit as st
import pandas as pd
import torch
import torch.nn as nn
import joblib
import sqlite3
import plotly.express as px
from pathlib import Path

from auth_db import register_user, login_user


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RecoMind AI",
    page_icon="🛍️",
    layout="wide"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main background and default text */
.stApp {
    background-color: #f4f7fc;
}

/* Main content */
section[data-testid="stMain"] {
    background-color: #f4f7fc;
}

/* Main text color */
.stApp [data-testid="stMain"] p,
.stApp [data-testid="stMain"] label,
.stApp [data-testid="stMain"] span,
.stApp [data-testid="stMain"] li,
.stApp [data-testid="stMain"] h1,
.stApp [data-testid="stMain"] h2,
.stApp [data-testid="stMain"] h3,
.stApp [data-testid="stMain"] h4,
.stApp [data-testid="stMain"] h5 {
    color: #142b50;
}

/* Main title */
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #142b50 !important;
    margin-bottom: 8px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #101b32;
}

section[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Sidebar radio labels */
section[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #ffffff !important;
}

/* Login and Signup radio buttons */
.stApp [data-testid="stMain"] [role="radiogroup"] label {
    color: #142b50 !important;
    font-weight: 600;
}

.stApp [data-testid="stMain"] [role="radiogroup"] label p {
    color: #142b50 !important;
}

/* Input labels */
.stApp [data-testid="stMain"] .stTextInput label {
    color: #142b50 !important;
    font-weight: 600;
}

/* Input fields */
.stTextInput input {
    background-color: #ffffff !important;
    color: #142b50 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
}

/* Input placeholders */
.stTextInput input::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}

/* Selectbox */
.stSelectbox label {
    color: #142b50 !important;
    font-weight: 600;
}

/* Product cards */
.product-card {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce4ef;
    margin-bottom: 14px;
}

.product-card h3,
.product-card h4,
.product-card p {
    color: #142b50 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    border-radius: 8px;
    font-weight: 600;
}

/* Metrics */
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #142b50 !important;
}

/* Captions */
.stApp [data-testid="stMain"] .stCaption {
    color: #52647e !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    color: #142b50;
}

/* Divider */
hr {
    border-color: #dce4ef;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# TWO TOWER MODEL
# =====================================================

class TwoTowerModel(nn.Module):

    def __init__(
        self,
        num_users,
        num_products,
        embedding_dim=32
    ):

        super().__init__()

        self.user_embedding = nn.Embedding(
            num_users,
            embedding_dim
        )

        self.product_embedding = nn.Embedding(
            num_products,
            embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim)
        )

        self.product_tower = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim)
        )

    def forward(self, users, products):

        user_vector = self.user_tower(
            self.user_embedding(users)
        )

        product_vector = self.product_tower(
            self.product_embedding(products)
        )

        return (
            user_vector * product_vector
        ).sum(dim=1)


# =====================================================
# LOAD DATA AND TRAINED MODEL
# =====================================================

@st.cache_resource
def load_data():

    products = pd.read_csv(
        "data/products.csv"
    )

    interactions = pd.read_csv(
        "data/interactions.csv"
    )

    user_encoder = joblib.load(
        "models/user_encoder.pkl"
    )

    product_encoder = joblib.load(
        "models/product_encoder.pkl"
    )

    model = TwoTowerModel(
        len(user_encoder.classes_),
        len(product_encoder.classes_)
    )

    model.load_state_dict(
        torch.load(
            "models/two_tower_model.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return (
        products,
        interactions,
        user_encoder,
        product_encoder,
        model
    )


try:

    (
        products,
        interactions,
        user_encoder,
        product_encoder,
        model
    ) = load_data()

except Exception as e:

    st.error(
        f"Model loading error: {e}"
    )

    st.stop()


# =====================================================
# SESSION STATE
# =====================================================

if "user" not in st.session_state:
    st.session_state.user = None

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None


# =====================================================
# LOGIN AND SIGNUP
# =====================================================

if st.session_state.user is None:

    st.markdown(
        '<div class="main-title">🛍️ RecoMind AI</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Your Personal AI Shopping Assistant"
    )

    st.write("")

    st.markdown(
        "### Welcome to RecoMind AI"
    )

    auth_mode = st.radio(
        "Select Login or Create Account",
        ["Login", "Create Account"],
        horizontal=True,
        key="auth_mode"
    )

    st.divider()

    # -------------------------------------------------
    # LOGIN
    # -------------------------------------------------

    if auth_mode == "Login":

        st.subheader(
            "Welcome Back!"
        )

        st.write(
            "Login to explore personalized product recommendations."
        )

        with st.form("login_form"):

            email = st.text_input(
                "Email Address",
                placeholder="Enter your email"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )

            login_button = st.form_submit_button(
                "Login",
                type="primary",
                use_container_width=True
            )

            if login_button:

                if not email.strip() or not password:

                    st.warning(
                        "Please enter your email and password."
                    )

                else:

                    try:

                        user = login_user(
                            email.strip(),
                            password
                        )

                        if user:

                            st.session_state.user = user
                            st.session_state.cart = {}
                            st.session_state.recommendations = None

                            st.success(
                                "Login successful!"
                            )

                            st.rerun()

                        else:

                            st.error(
                                "Invalid email or password. "
                                "Please check your details or create an account."
                            )

                    except Exception as e:

                        st.error(
                            f"Login error: {e}"
                        )

    # -------------------------------------------------
    # SIGNUP
    # -------------------------------------------------

    elif auth_mode == "Create Account":

        st.subheader(
            "Create Your Account"
        )

        st.write(
            "Register to enjoy your personalized AI shopping experience."
        )

        with st.form("signup_form"):

            name = st.text_input(
                "Full Name",
                placeholder="Enter your full name"
            )

            new_email = st.text_input(
                "Email Address",
                placeholder="Enter your email"
            )

            new_password = st.text_input(
                "Create Password",
                type="password",
                placeholder="Minimum 8 characters"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                placeholder="Re-enter your password"
            )

            signup_button = st.form_submit_button(
                "Create Account",
                type="primary",
                use_container_width=True
            )

            if signup_button:

                if not name.strip():

                    st.error(
                        "Please enter your full name."
                    )

                elif not new_email.strip():

                    st.error(
                        "Please enter your email address."
                    )

                elif (
                    "@" not in new_email
                    or "." not in new_email.split("@")[-1]
                ):

                    st.error(
                        "Please enter a valid email address."
                    )

                elif len(new_password) < 8:

                    st.error(
                        "Password must contain at least 8 characters."
                    )

                elif new_password != confirm_password:

                    st.error(
                        "Passwords do not match."
                    )

                else:

                    try:

                        # Assign a demo recommendation profile

                        with sqlite3.connect(
                            "data/users.db"
                        ) as conn:

                            count = conn.execute(
                                "SELECT COUNT(*) FROM users"
                            ).fetchone()[0]

                        model_user_id = (
                            f"U{(count % len(user_encoder.classes_)) + 1:03d}"
                        )

                        success, message = register_user(
                            name.strip(),
                            new_email.strip(),
                            new_password,
                            model_user_id
                        )

                        if success:

                            st.success(
                                "Account created successfully!"
                            )

                            st.info(
                                f"Your recommendation profile: {model_user_id}"
                            )

                            st.info(
                                "Select Login above and sign in with your new account."
                            )

                        else:

                            st.error(message)

                    except Exception as e:

                        st.error(
                            f"Account creation error: {e}"
                        )

    st.stop()


# =====================================================
# LOGGED IN USER
# =====================================================

user = st.session_state.user


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title(
    "🛍️ RecoMind AI"
)

st.sidebar.write(
    f"Welcome, {user['name']}!"
)

st.sidebar.caption(
    user["email"]
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "AI Recommendations",
        "Product Catalog",
        "My Cart"
    ]
)

st.sidebar.divider()

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    st.session_state.user = None
    st.session_state.cart = {}
    st.session_state.recommendations = None

    st.rerun()


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">RecoMind AI</div>',
    unsafe_allow_html=True
)

st.caption(
    "Discover products selected for your interests."
)

st.divider()


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.subheader(
        f"Hello, {user['name']}! 👋"
    )

    st.write(
        "Welcome to your personalized shopping store."
    )

    search = st.text_input(
        "🔍 Search Products",
        placeholder="Search laptop, shoes, books..."
    )

    category = st.selectbox(
        "Shop by Category",
        ["All"] + sorted(
            products["category"].unique().tolist()
        )
    )

    filtered = products.copy()

    if search:

        filtered = filtered[
            filtered["product_name"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    if category != "All":

        filtered = filtered[
            filtered["category"] == category
        ]

    st.subheader(
        "Explore Products"
    )

    if filtered.empty:

        st.warning(
            "No matching products found."
        )

    else:

        cols = st.columns(3)

        for index, (_, product) in enumerate(
            filtered.iterrows()
        ):

            with cols[index % 3]:

                st.markdown(
                    f"""
                    <div class="product-card">
                        <h3>{product['product_name']}</h3>
                        <p>{product['category']}</p>
                        <h4>₹{product['price']:,.0f}</h4>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if st.button(
                    "🛒 Add to Cart",
                    key=f"home_{product['product_id']}",
                    use_container_width=True
                ):

                    pid = product["product_id"]

                    st.session_state.cart[pid] = (
                        st.session_state.cart.get(pid, 0) + 1
                    )

                    st.success(
                        f"{product['product_name']} added to cart!"
                    )


# =====================================================
# AI RECOMMENDATIONS
# =====================================================

elif page == "AI Recommendations":

    st.subheader(
        "✨ Recommended For You"
    )

    st.write(
        "Our Two-Tower AI model ranks products for your profile."
    )

    model_user_id = user["model_user_id"]

    try:

        user_idx = int(
            user_encoder.transform(
                [model_user_id]
            )[0]
        )

    except ValueError:

        st.error(
            "Recommendation profile not found in the trained model."
        )

        st.stop()

    if st.button(
        "Generate My Recommendations",
        type="primary"
    ):

        product_ids = torch.arange(
            len(product_encoder.classes_),
            dtype=torch.long
        )

        user_ids = torch.full(
            (len(product_ids),),
            user_idx,
            dtype=torch.long
        )

        with torch.no_grad():

            scores = model(
                user_ids,
                product_ids
            )

        results = products.copy()

        results["score"] = scores.numpy()

        purchased = interactions[
            interactions["user_id"] == model_user_id
        ]["product_id"].unique()

        results = results[
            ~results["product_id"].isin(purchased)
        ]

        results = results.sort_values(
            "score",
            ascending=False
        ).head(5)

        st.session_state.recommendations = results

    results = st.session_state.recommendations

    if results is not None:

        if results.empty:

            st.info(
                "No new products available."
            )

        else:

            for rank, (_, product) in enumerate(
                results.iterrows(),
                start=1
            ):

                st.markdown(
                    f"""
                    <div class="product-card">
                        <h3>🏆 #{rank} {product['product_name']}</h3>
                        <p>Category: {product['category']}</p>
                        <h4>₹{product['price']:,.0f}</h4>
                        <p>AI Ranking Score: {product['score']:.3f}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if st.button(
                    "🛒 Add to Cart",
                    key=f"recommend_{product['product_id']}"
                ):

                    pid = product["product_id"]

                    st.session_state.cart[pid] = (
                        st.session_state.cart.get(pid, 0) + 1
                    )

                    st.success(
                        "Added to cart!"
                    )


# =====================================================
# PRODUCT CATALOG
# =====================================================

elif page == "Product Catalog":

    st.subheader(
        "📦 Complete Product Catalog"
    )

    st.dataframe(
        products,
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "Total Products",
        len(products)
    )

    category_counts = (
        products["category"]
        .value_counts()
        .reset_index()
    )

    category_counts.columns = [
        "Category",
        "Products"
    ]

    fig = px.pie(
        category_counts,
        names="Category",
        values="Products",
        title="Product Category Distribution"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# SHOPPING CART
# =====================================================

elif page == "My Cart":

    st.subheader(
        "🛒 My Shopping Cart"
    )

    if not st.session_state.cart:

        st.info(
            "Your shopping cart is empty."
        )

    else:

        total = 0

        for pid, quantity in list(
            st.session_state.cart.items()
        ):

            matching_product = products[
                products["product_id"] == pid
            ]

            if matching_product.empty:
                continue

            product = matching_product.iloc[0]

            amount = (
                product["price"] * quantity
            )

            total += amount

            col1, col2, col3 = st.columns(
                [3, 1, 1]
            )

            col1.write(
                f"**{product['product_name']}**"
            )

            col2.write(
                f"Qty: {quantity}"
            )

            col3.write(
                f"₹{amount:,.0f}"
            )

            if st.button(
                "Remove",
                key=f"remove_{pid}"
            ):

                del st.session_state.cart[pid]

                st.rerun()

        st.divider()

        st.metric(
            "Total Cart Value",
            f"₹{total:,.2f}"
        )

        st.caption(
            "Demo cart only. Checkout and payment are not enabled."
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "RecoMind AI | Two-Tower Deep Learning Recommendation System"
)
