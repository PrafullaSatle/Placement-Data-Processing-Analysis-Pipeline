from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ConversationHandler, filters, ContextTypes
import os
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
import joblib
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ====== Load model ======
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / 'placement_model.joblib')

# ====== Conversation States ======
(
    CGPA, INTERNSHIPS, PROJECTS, CERTS,
    APTITUDE, SOFTSKILLS, EXTRA, TRAINING,
    SSC, HSC
) = range(10)

# ====== Store user inputs ======
user_data = {}

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Welcome to Career Guide Bot!\nLet's evaluate your placement readiness.")
    await update.message.reply_text("Enter your CGPA:")
    return CGPA

# ====== Sequential input handlers ======
async def get_cgpa(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["CGPA"] = float(update.message.text)
    await update.message.reply_text("Number of Internships done:")
    return INTERNSHIPS

async def get_internships(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["Internships"] = int(update.message.text)
    await update.message.reply_text("Number of Projects done:")
    return PROJECTS

async def get_projects(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["Projects"] = int(update.message.text)
    await update.message.reply_text("Number of Certifications/Workshops attended:")
    return CERTS

async def get_certs(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["Workshops/Certifications"] = int(update.message.text)
    await update.message.reply_text("Aptitude Test Score (out of 100):")
    return APTITUDE

async def get_aptitude(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["AptitudeTestScore"] = int(update.message.text)
    await update.message.reply_text("Soft Skills Rating (1-5):")
    return SOFTSKILLS

async def get_softskills(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["SoftSkillsRating"] = float(update.message.text)
    await update.message.reply_text("Did you participate in extracurricular activities? (yes/no):")
    return EXTRA

async def get_extra(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["ExtracurricularActivities"] = 1 if update.message.text.lower() == "yes" else 0
    await update.message.reply_text("Have you attended placement training? (yes/no):")
    return TRAINING

async def get_training(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["PlacementTraining"] = 1 if update.message.text.lower() == "yes" else 0
    await update.message.reply_text("SSC Marks (%):")
    return SSC

async def get_ssc(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["SSC_Marks"] = int(update.message.text)
    await update.message.reply_text("HSC Marks (%):")
    return HSC

# ====== Final handler: prediction and feedback ======
async def get_hsc(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_data["HSC_Marks"] = int(update.message.text)

# Create dataframe for prediction
    df = pd.DataFrame([user_data])

    # Predict
    prob = model.predict_proba(df)[0][1] * 100
    placed = prob >= 50

    # Base result message
    msg = f"📊 *Probability of Getting Placed:* `{prob:.2f}%`\n"
    if not placed:
        msg += "⚠️ You may need to improve your skills or experience.\n"
    else:
        msg += "✅ You're likely to get placed — but there's always room to grow!\n"

    # Send message
    await update.message.reply_text(msg, parse_mode="Markdown")

    # TODO: Add feedback generation here using your logic

    return ConversationHandler.END

# ====== Cancel Handler ======
async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Conversation cancelled.")
    return ConversationHandler.END

# ====== Main Function ======
def main():
    BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

    if not BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN is not set")

    app = ApplicationBuilder().token(BOT_TOKEN).build()

    conv_handler = ConversationHandler(
        entry_points=[CommandHandler("start", start)],
        states={
            CGPA: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_cgpa)],
            INTERNSHIPS: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_internships)],
            PROJECTS: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_projects)],
            CERTS: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_certs)],
            APTITUDE: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_aptitude)],
            SOFTSKILLS: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_softskills)],
            EXTRA: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_extra)],
            TRAINING: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_training)],
            SSC: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_ssc)],
            HSC: [MessageHandler(filters.TEXT & ~filters.COMMAND, get_hsc)],
        },
        fallbacks=[CommandHandler("cancel", cancel)]
    )

    app.add_handler(conv_handler)
    print("🤖 Bot is running...")
    app.run_polling()

# ====== Run the bot ======
if __name__ == "__main__":
    main()

