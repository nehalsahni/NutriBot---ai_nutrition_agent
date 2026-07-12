"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI NUTRITION AGENT — Flask Backend                                ║
║          Powered by IBM Watsonx.ai + Granite Models                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import json
import logging
from datetime import datetime
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from dotenv import load_dotenv
from ibm_watsonx_ai import APIClient, Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# ── local agent configuration (edit agent_config.py to customize) ──────────
from agent_config import (
    GRANITE_MODEL_ID,
    MODEL_PARAMS,
    QUICK_REPLIES,
    MEAL_PLAN_TEMPLATES,
    build_system_prompt,
)

# ── Environment & App Setup ──────────────────────────────────────────────────
load_dotenv()
from ibm_watsonx_ai import APIClient, Credentials
import os
from dotenv import load_dotenv

load_dotenv()

credentials = Credentials(
    api_key=os.getenv("IBM_API_KEY"),
    url=os.getenv("WATSONX_URL")
)

client = APIClient(credentials)

models = client.foundation_models.get_model_specs()

for model in models["resources"]:
    print(model["model_id"])

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-in-production")
CORS(app)

# ── Watsonx.ai Client (initialized once at startup) ──────────────────────────
def init_watsonx_client():
    """Initialize and return the Watsonx.ai model client."""
    api_key = os.getenv("IBM_API_KEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    url = os.getenv("WATSONX_URL", "https://eu-de.ml.cloud.ibm.com")

    if not api_key or not project_id:
        logger.error("IBM_API_KEY or WATSONX_PROJECT_ID not set in .env")
        return None

    try:
        credentials = Credentials(url=url, api_key=api_key)
        client = APIClient(credentials=credentials, project_id=project_id)

        # Map our config params to Watsonx GenParams keys
        params = {
            GenParams.MAX_NEW_TOKENS: MODEL_PARAMS["max_new_tokens"],
            GenParams.MIN_NEW_TOKENS: MODEL_PARAMS["min_new_tokens"],
            GenParams.TEMPERATURE: MODEL_PARAMS["temperature"],
            GenParams.TOP_P: MODEL_PARAMS["top_p"],
            GenParams.REPETITION_PENALTY: MODEL_PARAMS["repetition_penalty"],
            GenParams.STOP_SEQUENCES: MODEL_PARAMS["stop_sequences"],
        }
       
        model = ModelInference(
            model_id="ibm/granite-4-h-small",
            api_client=client,
            params=params,
            project_id=project_id,
        )
        logger.info(f"✅ Watsonx.ai connected — Model: {GRANITE_MODEL_ID}")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to connect to Watsonx.ai: {e}")
        return None


watsonx_model = init_watsonx_client()


# ── Helper: Format prompt for Granite instruction-tuned models ───────────────
def format_granite_prompt(system: str, history: list, user_message: str) -> str:
    """
    Format a chat prompt in the Granite instruct format:
    <|system|>...<|user|>...<|assistant|>
    """
    prompt = f"<|system|>\n{system}\n"
    for turn in history[-6:]:  # keep last 6 turns for context window safety
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"
    prompt += f"<|user|>\n{user_message}\n<|assistant|>\n"
    return prompt


# ── Helper: Generate AI response ─────────────────────────────────────────────
def generate_response(user_message: str, history: list, user_profile: dict = None) -> str:
    """Send a message to Watsonx.ai and return the response text."""
    if not watsonx_model:
        return (
            "⚠️ **Service Unavailable** — The AI model is not connected. "
            "Please check your `.env` credentials and restart the server.\n\n"
            "_Tip: Make sure `IBM_API_KEY` and `WATSONX_PROJECT_ID` are set correctly._"
        )

    system_prompt = build_system_prompt(user_profile)
    prompt = format_granite_prompt(system_prompt, history, user_message)

    try:
        logger.info(f"Sending prompt to Watsonx ({len(prompt)} chars)")
        response = watsonx_model.generate_text(prompt=prompt)
        text = response.strip() if isinstance(response, str) else str(response)
        logger.info(f"Response received ({len(text)} chars)")
        return text
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return (
            f"⚠️ **Error generating response**: {str(e)}\n\n"
            "Please try again or check the server logs."
        )


# ────────────────────────────────────────────────────────────────────────────
#  ROUTES
# ────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main application page."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Main chat endpoint.
    Body: { "message": str, "history": list, "profile": dict }
    Returns: { "response": str, "timestamp": str }
    """
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    history = data.get("history", [])
    profile = data.get("profile", {})

    if not user_message:
        return jsonify({"error": "Message cannot be empty"}), 400

    response_text = generate_response(user_message, history, profile)

    return jsonify({
        "response": response_text,
        "timestamp": datetime.now().isoformat(),
        "model": GRANITE_MODEL_ID,
    })


@app.route("/api/meal-plan", methods=["POST"])
def meal_plan():
    """
    Generate a meal plan from a template or custom request.
    Body: { "template": str, "profile": dict, "custom": str }
    """
    data = request.get_json(silent=True) or {}
    template_key = data.get("template", "")
    profile = data.get("profile", {})
    custom_prompt = data.get("custom", "")

    if template_key and template_key in MEAL_PLAN_TEMPLATES:
        prompt_text = MEAL_PLAN_TEMPLATES[template_key]
    elif custom_prompt:
        prompt_text = custom_prompt
    else:
        return jsonify({"error": "Provide 'template' key or 'custom' prompt"}), 400

    response_text = generate_response(prompt_text, [], profile)
    return jsonify({
        "plan": response_text,
        "template": template_key,
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/analyze-food", methods=["POST"])
def analyze_food():
    """
    Analyze nutritional content of a described meal.
    Body: { "food_description": str, "portion": str }
    """
    data = request.get_json(silent=True) or {}
    food_desc = (data.get("food_description") or "").strip()
    portion = data.get("portion", "1 serving")

    if not food_desc:
        return jsonify({"error": "food_description is required"}), 400

    prompt = (
        f"Analyze the nutritional content of this meal: '{food_desc}' (portion: {portion}).\n"
        "Provide:\n"
        "1. 📊 Estimated Calories\n"
        "2. 🥩 Macronutrients (Protein, Carbohydrates, Fat, Fiber) in grams\n"
        "3. 💊 Key Micronutrients (top 5 vitamins/minerals)\n"
        "4. ✅ Health Benefits\n"
        "5. ⚠️ Things to watch out for\n"
        "6. 💡 Healthier alternatives or improvements\n"
        "Format clearly with headers and use Indian food context where relevant."
    )

    response_text = generate_response(prompt, [], {})
    return jsonify({
        "analysis": response_text,
        "food": food_desc,
        "portion": portion,
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/bmi-advice", methods=["POST"])
def bmi_advice():
    """
    Calculate BMI and return AI-generated personalized advice.
    Body: { "weight": float, "height": float, "age": int, "gender": str, "goals": str }
    """
    data = request.get_json(silent=True) or {}

    try:
        weight = float(data.get("weight", 0))
        height_cm = float(data.get("height", 0))
        age = int(data.get("age", 25))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid weight, height, or age"}), 400

    if weight <= 0 or height_cm <= 0:
        return jsonify({"error": "Weight and height must be positive numbers"}), 400

    height_m = height_cm / 100
    bmi = round(weight / (height_m ** 2), 1)
    gender = data.get("gender", "not specified")
    goals = data.get("goals", "general wellness")

    # BMI classification
    if bmi < 18.5:
        category = "Underweight"
        emoji = "📉"
    elif bmi < 25:
        category = "Normal weight"
        emoji = "✅"
    elif bmi < 30:
        category = "Overweight"
        emoji = "⚠️"
    else:
        category = "Obese"
        emoji = "🔴"

    # Ideal weight range (Devine formula approximation)
    if gender.lower() in ["male", "m"]:
        ideal_low = round(50 + 0.9 * (height_cm - 152.4), 1)
    else:
        ideal_low = round(45.5 + 0.9 * (height_cm - 152.4), 1)
    ideal_high = round(ideal_low + 6, 1)

    prompt = (
        f"Person details:\n"
        f"- BMI: {bmi} ({category})\n"
        f"- Age: {age}, Gender: {gender}\n"
        f"- Weight: {weight} kg, Height: {height_cm} cm\n"
        f"- Health Goal: {goals}\n\n"
        f"Provide:\n"
        f"1. 🔍 BMI Analysis — what does {bmi} mean for this person\n"
        f"2. 🎯 Ideal weight range and how to reach it safely\n"
        f"3. 🍱 Recommended daily calorie intake (use Harris-Benedict formula)\n"
        f"4. 🥗 Top 5 dietary recommendations specific to their BMI category\n"
        f"5. 🏃 Exercise recommendations to complement the diet\n"
        f"6. 📅 Realistic timeline and milestone targets\n"
        f"Use Indian food examples and context."
    )

    response_text = generate_response(prompt, [], {})

    return jsonify({
        "bmi": bmi,
        "category": category,
        "emoji": emoji,
        "ideal_weight_range": f"{ideal_low}–{ideal_high} kg",
        "advice": response_text,
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/family-plan", methods=["POST"])
def family_plan():
    """
    Generate a family nutrition plan based on family members.
    Body: { "members": [ {name, age, gender, weight, height, conditions} ] }
    """
    data = request.get_json(silent=True) or {}
    members = data.get("members", [])

    if not members:
        return jsonify({"error": "Provide at least one family member"}), 400

    member_details = "\n".join([
        f"  - {m.get('name', 'Member')}: Age {m.get('age', '?')}, "
        f"{m.get('gender', 'not specified')}, "
        f"Weight: {m.get('weight', '?')}kg, "
        f"Conditions: {m.get('conditions', 'None')}"
        for m in members
    ])

    prompt = (
        f"Create a comprehensive family nutrition plan for this family:\n{member_details}\n\n"
        "Provide:\n"
        "1. 🏠 Family Meal Strategy — how to cook one meal that works for everyone\n"
        "2. 📅 7-Day family meal plan with Indian dishes\n"
        "3. 👶 Special considerations for each family member\n"
        "4. 🛒 Weekly grocery list for the family\n"
        "5. 🍱 Meal prep tips to save time\n"
        "6. 💧 Hydration goals for each family member\n"
        "Make it practical for an Indian household."
    )

    response_text = generate_response(prompt, [], {})
    return jsonify({
        "plan": response_text,
        "members": len(members),
        "timestamp": datetime.now().isoformat(),
    })


@app.route("/api/quick-replies", methods=["GET"])
def quick_replies():
    """Return the list of quick reply suggestions."""
    return jsonify({"suggestions": QUICK_REPLIES})


@app.route("/api/meal-templates", methods=["GET"])
def meal_templates():
    """Return available meal plan template keys and descriptions."""
    templates = {
        "weight_loss": "⚖️ Weight Loss Plan",
        "muscle_gain": "💪 Muscle Building Plan",
        "diabetes": "🩸 Diabetes-Friendly Plan",
        "heart_health": "❤️ Heart-Healthy Plan",
        "family": "👨‍👩‍👧‍👦 Family Nutrition Plan",
        "pcos": "🌸 PCOS Management Plan",
    }
    return jsonify({"templates": templates})


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model": GRANITE_MODEL_ID,
        "model_connected": watsonx_model is not None,
        "timestamp": datetime.now().isoformat(),
    })


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_ENV", "development") == "development"
    logger.info(f"🚀 Nutrition Agent starting on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
