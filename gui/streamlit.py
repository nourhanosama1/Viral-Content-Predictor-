import streamlit as st
import joblib
import numpy as np
from datetime import datetime
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="ViralAI — Post Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

* { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0a0a0f;
    color: #e8e8f0;
}
.stApp { background: #0a0a0f; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem; max-width: 1200px; }

.hero { text-align: center; padding: 3rem 0 2rem; }
.hero-label { font-size: 0.75rem; font-weight: 500; letter-spacing: 0.25em; text-transform: uppercase; color: #e8619a; margin-bottom: 1rem; }
.hero-title {
    font-family: 'Syne', sans-serif; font-size: 3.5rem; font-weight: 800; line-height: 1.1;
    background: linear-gradient(135deg, #ffffff 0%, #f4a0c4 50%, #e8619a 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; margin: 0 0 1rem;
}
.hero-sub { font-size: 1rem; color: #888; max-width: 500px; margin: 0 auto; line-height: 1.6; }

.section-title {
    font-family: 'Syne', sans-serif; font-size: 0.8rem; font-weight: 700;
    letter-spacing: 0.15em; text-transform: uppercase; color: #e8619a;
    margin-bottom: 1rem; padding-bottom: 0.5rem; border-bottom: 1px solid #1e1218;
}

.tag-badge {
    display: inline-block; background: #1e1218; border: 1px solid #3e1e2e;
    border-radius: 20px; padding: 0.25rem 0.75rem; font-size: 0.8rem; color: #f4a0c4; margin: 0.2rem;
}

.result-container {
    background: linear-gradient(135deg, #12121a, #1a1228);
    border: 1px solid #6e2e4a; border-radius: 20px; padding: 2.5rem; text-align: center; margin-top: 1rem;
}
.result-label { font-size: 0.75rem; letter-spacing: 0.2em; text-transform: uppercase; color: #666; margin-bottom: 0.5rem; }
.result-score { font-family: 'Syne', sans-serif; font-size: 5rem; font-weight: 800; line-height: 1; margin-bottom: 0.5rem; }
.result-verdict { font-size: 1.1rem; font-weight: 500; }
.viral-yes { color: #4ade80; }
.viral-no { color: #f87171; }
.viral-maybe { color: #fbbf24; }

.model-row { display: flex; align-items: center; gap: 1rem; padding: 0.75rem 0; border-bottom: 1px solid #1e1218; }
.model-row:last-child { border-bottom: none; }
.model-name { font-family: 'Syne', sans-serif; font-weight: 600; font-size: 0.85rem; width: 130px; color: #ccc; }
.model-bar-track { flex: 1; height: 6px; background: #1e1218; border-radius: 10px; overflow: hidden; }
.model-bar-fill { height: 100%; border-radius: 10px; }
.model-pct { font-family: 'Syne', sans-serif; font-weight: 700; font-size: 0.9rem; width: 50px; text-align: right; }

.rec-item {
    display: flex; align-items: flex-start; gap: 0.75rem; padding: 0.9rem;
    background: #0e0e18; border: 1px solid #1e1218; border-radius: 10px; margin-bottom: 0.6rem;
}
.rec-icon { font-size: 1.1rem; flex-shrink: 0; margin-top: 1px; }
.rec-text { font-size: 0.88rem; color: #aaa; line-height: 1.5; }
.rec-text strong { color: #e8e8f0; }

.timing-card {
    background: linear-gradient(135deg, #0e1018, #131020);
    border: 1px solid #1e2a3e; border-radius: 12px; padding: 1.25rem; text-align: center;
}
.timing-verdict { font-family: 'Syne', sans-serif; font-size: 1.1rem; font-weight: 700; margin-bottom: 0.4rem; }
.timing-detail { font-size: 0.85rem; color: #888; }
.good-time { color: #4ade80; }
.bad-time { color: #f87171; }
.ok-time { color: #fbbf24; }

.detected-badge {
    display: inline-block; background: #1a2a1a; border: 1px solid #2e4e2e;
    border-radius: 8px; padding: 0.4rem 0.9rem; font-size: 0.82rem; color: #4ade80; margin-top: 0.5rem;
}

.stTextArea textarea { background: #0e0e18 !important; border: 1px solid #2e1520 !important; border-radius: 10px !important; color: #e8e8f0 !important; }
.stSelectbox > div > div { background: #0e0e18 !important; border: 1px solid #2e1520 !important; border-radius: 10px !important; color: #e8e8f0 !important; }
div[data-baseweb="select"] { background: #0e0e18 !important; }
.stButton > button {
    background: linear-gradient(135deg, #e8619a, #c4446e) !important;
    color: white !important; border: none !important; border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
    font-size: 1rem !important; padding: 0.75rem 2.5rem !important; width: 100% !important; letter-spacing: 0.05em !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
.stTextInput input { background: #0e0e18 !important; border: 1px solid #2e1520 !important; border-radius: 10px !important; color: #e8e8f0 !important; }
.stDateInput input { background: #0e0e18 !important; border: 1px solid #2e1520 !important; color: #e8e8f0 !important; }
.streamlit-expanderHeader { background: #12121a !important; border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)


# ─── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    base = os.path.join(os.path.dirname(__file__), '..', 'data')
    m = {}
    try:
        m['nb'] = joblib.load(os.path.join(base, 'nb_model.pkl'))
        m['nb_scaler'] = joblib.load(os.path.join(base, 'nb_scaler.pkl'))
    except: m['nb'] = None
    try:
        m['rf'] = joblib.load(os.path.join(base, 'rf_model.pkl'))
    except: m['rf'] = None
    try:
        m['knn'] = joblib.load(os.path.join(base, 'knn_model.pkl'))
        m['knn_scaler'] = joblib.load(os.path.join(base, 'knn_scaler.pkl'))
    except: m['knn'] = None
    return m

models = load_models()

# ─── Constants ─────────────────────────────────────────────────────────────────
PLATFORM_MAP = {'Instagram': 0, 'TikTok': 1, 'X (Twitter)': 2, 'YouTube': 3}
CONTENT_MAP  = {'Carousel': 0, 'Image': 1, 'Reel / Short Video': 2, 'Text': 3, 'Video': 4}
DAY_MAP      = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3, 'Friday': 4, 'Saturday': 5, 'Sunday': 6}
PEAK_HOURS   = list(range(18, 23))
GOOD_DAYS    = [1, 2, 3]

TOPIC_KEYWORDS = {
    'Fashion':       ['outfit', 'fashion', 'style', 'ootd', 'clothes', 'wear', 'brand', 'luxury', 'aesthetic', 'fit', 'drip'],
    'Food':          ['food', 'recipe', 'cook', 'eat', 'meal', 'dish', 'restaurant', 'taste', 'chef', 'yummy'],
    'Fitness':       ['workout', 'gym', 'fitness', 'health', 'exercise', 'training', 'muscle', 'body', 'gains'],
    'Travel':        ['travel', 'trip', 'vacation', 'explore', 'adventure', 'destination', 'flight', 'hotel', 'beach'],
    'Tech':          ['tech', 'ai', 'software', 'app', 'code', 'programming', 'innovation', 'digital'],
    'Entertainment': ['funny', 'meme', 'comedy', 'viral', 'trend', 'challenge', 'dance', 'music', 'prank','fun'],
    'Business':      ['money', 'business', 'entrepreneur', 'invest', 'startup', 'growth', 'investments'],
    'Lifestyle':     ['life', 'daily', 'routine', 'morning', 'vlog', 'day', 'home', 'decor', 'mindset'],
}

# ─── Helper Functions ──────────────────────────────────────────────────────────
def count_hashtags(text):
    if not text.strip(): return [], 0
    tags = re.findall(r'#\w+', text)
    if not tags:
        tags = ['#' + w.lstrip('#') for w in text.split() if w.strip()]
    return tags, len(tags)

def detect_topic(caption, hashtags_text):
    combined = (caption + ' ' + hashtags_text).lower()
    scores = {t: sum(1 for kw in kws if kw in combined) for t, kws in TOPIC_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else 'General'

def detect_sentiment(caption):
    positive = ['love', 'amazing', 'great', 'best', 'beautiful', 'awesome', 'perfect', 'incredible', 'happy', 'excited', 'blessed', 'grateful', 'stunning', 'fire', 'insane', 'unreal', 'obsessed','like']
    negative = ['hate', 'bad', 'worst', 'terrible', 'awful', 'sad', 'angry', 'disappointed', 'fail', 'broken', 'ugly', 'boring']
    cap = caption.lower()
    pos = sum(1 for w in positive if w in cap)
    neg = sum(1 for w in negative if w in cap)
    if pos > neg: return min(0.3 + pos * 0.1, 1.0)
    if neg > pos: return max(-0.3 - neg * 0.1, -1.0)
    return 0.1

def auto_detect_content_type(uploaded_file, caption, hashtags_text, platform=''):
    combined = (caption + ' ' + hashtags_text).lower()
    
    if uploaded_file:
        if uploaded_file.type.startswith('video'):
            if any(kw in combined for kw in ['reel', 'short', 'fyp', 'foryou']):
                return 'Reel / Short Video', '🎬 Reel detected'
            return 'Video', '🎥 Video detected'
        if uploaded_file.type.startswith('image'):
            if any(kw in combined for kw in ['carousel', 'swipe', 'slide']):
                return 'Carousel', '🖼️ Carousel detected'
            return 'Image', '📸 Image detected'
    
    if any(kw in combined for kw in ['reel', 'short', 'fyp', 'foryou']):
        return 'Reel / Short Video', '🎬 Reel detected from caption'
    if any(kw in combined for kw in ['carousel', 'swipe', 'slide']):
        return 'Carousel', '🖼️ Carousel detected from caption'
    if any(kw in combined for kw in ['video', 'watch', 'vlog']):
        return 'Video', '🎥 Video detected from caption'
    if not uploaded_file and caption.strip():
        return 'Text', '📝 Text post detected'
    
    return None, None

def get_timing_advice(hour, day_name):
    day_idx = DAY_MAP[day_name]
    is_peak = hour in PEAK_HOURS
    is_weekend = day_idx >= 5
    if is_peak and day_idx in GOOD_DAYS:
        return "✅ Perfect Time to Post", f"{day_name} evening is peak engagement.", "good-time", "", is_peak, is_weekend
    elif is_peak:
        return "🟡 Good Time", "Evening is solid — mid-week days are even better.", "ok-time", "💡 Best: Tue–Thu, 7PM–9PM", is_peak, is_weekend
    elif day_idx in GOOD_DAYS:
        return "🟡 Good Day, Wrong Hour", f"{day_name} is great — post between 6–10PM.", "ok-time", "💡 Best window: 7PM–9PM", is_peak, is_weekend
    elif is_weekend:
        return "⚠️ Weekend — Lower Reach", "Weekends have lower organic reach.", "bad-time", "💡 Schedule for Tue–Thu instead", is_peak, is_weekend
    else:
        return "❌ Not Ideal", f"{hour}:00 on {day_name} isn't a peak window.", "bad-time", "💡 Best: Tue–Thu, 7PM–9PM", is_peak, is_weekend

def predict_all(features):
    results = {}
    if models.get('nb') and models.get('nb_scaler'):
        try:
            prob = models['nb'].predict_proba(models['nb_scaler'].transform(features))[0][1]
            results['Naive Bayes'] = {'prob': prob, 'color': '#f472b6', 'accuracy': '84%'}
        except: pass
    if models.get('rf'):
        try:
            prob = models['rf'].predict_proba(features)[0][1]
            results['Random Forest'] = {'prob': prob, 'color': '#fb7eb3', 'accuracy': '83.25%'}
        except: pass
    if models.get('knn') and models.get('knn_scaler'):
        try:
            prob = models['knn'].predict_proba(models['knn_scaler'].transform(features))[0][1]
            results['KNN'] = {'prob': prob, 'color': '#fda4cf', 'accuracy': '80.5%'}
        except: pass
    return results

def get_recommendations(hashtag_count, sentiment, hour, day_name, platform_name,
                         content_name, caption_len, topic, is_peak, avg_prob=1.0):
    recs = []
    if hashtag_count < 3:
        recs.append(('⚡', f'Add more hashtags. You have {hashtag_count} — aim for 3+ for max discovery.'))
    elif hashtag_count > 10:
        recs.append(('✂️', f'Too many hashtags ({hashtag_count}). Keep it under 10 — over-tagging looks spammy.'))
    else:
        recs.append(('✅', f'Good hashtag count ({hashtag_count}). You are in the sweet spot!'))
    if sentiment > 0.8:
        recs.append(('⚠️', 'Very positive tone. Data shows viral posts often have neutral or edgy sentiment — consider adding a hook or controversy.'))
    elif sentiment < -0.5:
        recs.append(('🔥', 'Strong sentiment detected. Controversial or emotional content tends to drive higher engagement.'))
    if caption_len < 50:
        recs.append(('📝', 'Caption too short. Add a hook, story, or CTA like "Save this!" or "Tag a friend."'))
    elif caption_len > 300:
        recs.append(('✂️', 'Caption might be too long. Lead with your hook — most platforms truncate at 125 chars.'))
    if content_name == 'Reel / Short Video':
        recs.append(('🎬', 'Reels get highest reach. Make sure the first 3 seconds are attention-grabbing.'))
    elif content_name == 'Text':
        recs.append(('📊', 'Text post detected. Adding an image or carousel can boost engagement significantly.'))
    elif content_name == 'Carousel':
        recs.append(('🖼️', 'Carousels get saved a lot. End with a strong CTA slide like "Save for later."'))
    if not is_peak and avg_prob < 0.9:
        recs.append(('🕐', f'Wrong posting time. Currently {hour}:00 — schedule for 7PM–9PM on a weekday.'))
    recs.append(('🎯', f'Topic: {topic}. Make sure your top hashtag targets this niche directly.'))
    return recs

def draw_graphs():
    hours = list(range(24))
    hour_scores = [0.50, 0.67, 0.62, 0.51, 0.65, 0.42, 0.56, 0.58, 0.53, 0.54,
                   0.63, 0.55, 0.57, 0.54, 0.56, 0.55, 0.58, 0.55, 0.60, 0.59,
                   0.55, 0.53, 0.54, 0.51]
    colors_h = ['#e8619a' if h in PEAK_HOURS else '#2e1520' for h in hours]

    fig1, ax1 = plt.subplots(figsize=(5.5, 2.2))
    fig1.patch.set_facecolor('#0e0e18')
    ax1.set_facecolor('#0e0e18')
    ax1.bar(hours, hour_scores, color=colors_h, width=0.7)
    ax1.set_xlabel('Hour of Day', color='#888', fontsize=7)
    ax1.set_ylabel('Viral Rate', color='#888', fontsize=7)
    ax1.set_title('Best Hours to Post  (pink = peak)', color='#e8e8f0', fontsize=8, pad=6)
    ax1.tick_params(colors='#666', labelsize=6)
    ax1.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax1.set_xlim(-0.5, 23.5)
    ax1.set_ylim(0.3, 0.75)
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()

    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    day_scores = [0.52, 0.55, 0.57, 0.57, 0.51, 0.51, 0.56]
    colors_d = ['#e8619a' if i in GOOD_DAYS else '#2e1520' for i in range(7)]

    fig2, ax2 = plt.subplots(figsize=(5.5, 2.2))
    fig2.patch.set_facecolor('#0e0e18')
    ax2.set_facecolor('#0e0e18')
    ax2.bar(days, day_scores, color=colors_d, width=0.6)
    ax2.set_xlabel('Day of Week', color='#888', fontsize=7)
    ax2.set_ylabel('Viral Rate', color='#888', fontsize=7)
    ax2.set_title('Best Days to Post  (pink = peak)', color='#e8e8f0', fontsize=8, pad=6)
    ax2.tick_params(colors='#666', labelsize=6)
    ax2.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax2.set_ylim(0.4, 0.65)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# ─── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-label">⚡ AI-Powered</div>
    <div class="hero-title">Will Your Post Go Viral?</div>
    <div class="hero-sub">Upload your content, fill in the details, and get an instant virality prediction powered by 3 ML models.</div>
</div>
""", unsafe_allow_html=True)

# ─── Layout ────────────────────────────────────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown('<p class="section-title">📎 Content Upload</p>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload", type=['jpg', 'jpeg', 'png', 'mp4', 'mov'], label_visibility="collapsed")
    if uploaded_file:
        if uploaded_file.type.startswith('image'):
            st.image(uploaded_file, use_container_width=True)
        else:
            st.video(uploaded_file)
        st.success(f"✅ {uploaded_file.name} uploaded")

    st.divider()

    st.markdown('<p class="section-title">✍️ Caption & Hashtags</p>', unsafe_allow_html=True)
    caption = st.text_area("Caption", height=110, label_visibility="collapsed",
                           placeholder="Write your caption here...")
    hashtags_input = st.text_input("Hashtags", label_visibility="collapsed",
                                   placeholder="Add your hashtags")

    st.divider()

    st.markdown('<p class="section-title">📱 Platform & Settings</p>', unsafe_allow_html=True)
    platform = st.selectbox("Platform", list(PLATFORM_MAP.keys()))
    lang_match = st.checkbox("Content language matches audience region", value=True)

    st.divider()

    st.markdown('<p class="section-title">🕐 Posting Schedule</p>', unsafe_allow_html=True)
    post_date = st.date_input("Post Date", value=datetime.today())
    post_hour = st.slider("Post Hour (24h format)", min_value=0, max_value=23, value=19, format="%d:00")

with right:
    # Compute
    hashtag_list, hashtag_count = count_hashtags(hashtags_input)
    sentiment  = detect_sentiment(caption)
    topic      = detect_topic(caption, hashtags_input)
    day_name   = post_date.strftime('%A')
    hour       = post_hour
    is_peak    = hour in PEAK_HOURS
    is_weekend = DAY_MAP[day_name] >= 5
    content_type, content_msg = auto_detect_content_type(uploaded_file, caption, hashtags_input, platform)

    # Live Detection
    st.markdown('<p class="section-title">🔍 Live Detection</p>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)
    with d1:
        delta = "Good ✅" if 3 <= hashtag_count <= 10 else ("Add more ⚠️" if hashtag_count < 3 else "Too many ⚠️")
        st.metric("Hashtags", hashtag_count, delta=delta)
    with d2:
        sent_label = "Positive 🔥" if sentiment > 0.2 else ("Negative 😐" if sentiment < -0.1 else "Neutral")
        st.metric("Sentiment", sent_label)
    with d3:
        st.metric("Topic", topic)

    st.markdown(f'<div class="detected-badge">🤖 Content Type: <strong>{content_type}</strong> — {content_msg}</div>', unsafe_allow_html=True)

    if hashtag_list:
        tags_html = ''.join([f'<span class="tag-badge">{t}</span>' for t in hashtag_list[:15]])
        st.markdown(f'<div style="margin-top:0.75rem">{tags_html}</div>', unsafe_allow_html=True)

    st.divider()

    # Timing
    st.markdown('<p class="section-title">⏰ Timing Analysis</p>', unsafe_allow_html=True)
    t_verdict, t_detail, t_cls, t_suggestion, _, _ = get_timing_advice(hour, day_name)
    st.markdown(f"""
    <div class="timing-card">
        <div class="timing-verdict {t_cls}">{t_verdict}</div>
        <div class="timing-detail">{t_detail}</div>
        {"<div style='margin-top:0.5rem;font-size:0.82rem;color:#e8619a'>" + t_suggestion + "</div>" if t_suggestion else ""}
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Graphs
    st.markdown('<p class="section-title">📊 Best Times to Post</p>', unsafe_allow_html=True)
    draw_graphs()

    st.divider()

    # Predict
    predict_clicked = st.button("⚡ Predict Virality", use_container_width=True)

    if predict_clicked:
        features = np.array([[
    hashtag_count, hour, DAY_MAP[day_name],
    PLATFORM_MAP[platform], CONTENT_MAP[content_type or 'Image'],
    sentiment, int(lang_match), int(is_peak), int(is_weekend), 10000
     ]])
        results = predict_all(features)

        if not results:
            st.error("⚠️ Models not found. Make sure pkl files are in the data/ folder.")
        else:
            probs    = [v['prob'] for v in results.values()]
            avg_prob = np.mean(probs)
            pct      = int(avg_prob * 100)

            if avg_prob >= 0.65:
                verdict, v_cls = "🔥 High Viral Potential", "viral-yes"
            elif avg_prob >= 0.4:
                verdict, v_cls = "🟡 Moderate Potential", "viral-maybe"
            else:
                verdict, v_cls = "📉 Low Viral Potential", "viral-no"

            st.markdown(f"""
            <div class="result-container">
                <div class="result-label">Overall Virality Score</div>
                <div class="result-score {v_cls}">{pct}%</div>
                <div class="result-verdict {v_cls}">{verdict}</div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("📊 Learn More — Model Breakdown"):
                for model_name, data in results.items():
                    p, color, acc = int(data['prob'] * 100), data['color'], data['accuracy']
                    st.markdown(f"""
                    <div class="model-row">
                        <div class="model-name">{model_name}</div>
                        <div class="model-bar-track">
                            <div class="model-bar-fill" style="width:{p}%;background:{color}"></div>
                        </div>
                        <div class="model-pct" style="color:{color}">{p}%</div>
                    </div>
                    <div style="font-size:0.72rem;color:#555;margin-left:130px;padding-bottom:0.25rem">Accuracy: {acc}</div>
                    """, unsafe_allow_html=True)

            st.markdown('<p class="section-title" style="margin-top:1.25rem">💡 Recommendations</p>', unsafe_allow_html=True)
            recs = get_recommendations(
                hashtag_count, sentiment, hour, day_name, platform,
                content_type, len(caption), topic, is_peak, avg_prob
            )
            for item in recs:
                icon, text = item[0], item[1]
                st.markdown(f"""
                <div class="rec-item">
                    <span class="rec-icon">{icon}</span>
                    <span class="rec-text">{text}</span>
                </div>
                """, unsafe_allow_html=True)