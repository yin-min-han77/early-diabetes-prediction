from flask import Flask, render_template, request, flash, redirect, url_for
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import pickle
import pandas as pd

from dotenv import load_dotenv
load_dotenv()
import os  

app = Flask(__name__)
app.secret_key = os.getenv("MY_SECRECT_KEY")

EMAIL_ADDRESS  = os.getenv("EMAIL_ADDRESS")
EMAIL_PASSWORD = os.getenv("xeor cmfb hzgc raiu")
RECEIVER_EMAIL = os.getenv("RECEIVER_EMAIL")

# ── Load Model
with open('diabetes_model.pkl', 'rb') as file:
    model = pickle.load(file)

# ── Routes
@app.route('/')
def home():
    return render_template("home.html")

@app.route('/predict', methods=["GET", "POST"])
def predict():
    prediction = None

    if request.method == "POST":
        new_patient = pd.DataFrame([{
            'age':                int(request.form['age']),
            'gender':             int(request.form['gender']),
            'polyuria':           int(request.form['polyuria']),
            'polydipsia':         int(request.form['polydipsia']),
            'sudden_weight_loss': int(request.form['sudden_weight_loss']),
            'weakness':           int(request.form['weakness']),
            'polyphagia':         int(request.form['polyphagia']),
            'genital_thrush':     int(request.form['genital_thrush']),
            'visual_blurring':    int(request.form['visual_blurring']),
            'itching':            int(request.form['itching']),
            'irritability':       int(request.form['irritability']),
            'delayed_healing':    int(request.form['delayed_healing']),
            'partial_paresis':    int(request.form['partial_paresis']),
            'muscle_stiffness':   int(request.form['muscle_stiffness']),
            'alopecia':           int(request.form['alopecia']),
            'obesity':            int(request.form['obesity']),
        }])

        result     = model.predict(new_patient)[0]
        prediction = "Diabetic" if result == 1 else "Healthy"

    return render_template("predict.html", prediction=prediction)

@app.route('/contact', methods=['GET'])
def contact():
    return render_template("contact.html")

@app.route('/contact', methods=['POST'])
def send_email():
    full_name = request.form['name']
    email     = request.form['email']
    message   = request.form['message']

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)

        # ── Email
        msg_admin             = MIMEMultipart()
        msg_admin['From']     = EMAIL_ADDRESS
        msg_admin['To']       = RECEIVER_EMAIL
        msg_admin['Subject']  = f"New Contact Message from {full_name}"
        msg_admin['Reply-To'] = email
        body_admin = f"""
        New message received:

        Name    : {full_name}
        Email   : {email}
        Message : {message}
        """
        msg_admin.attach(MIMEText(body_admin, 'plain'))
        server.send_message(msg_admin)

        # ── Confirmation Email to User
        msg_user            = MIMEMultipart()
        msg_user['From']    = EMAIL_ADDRESS
        msg_user['To']      = email
        msg_user['Subject'] = "We received your message"
        body_user = f"""
        Dear {full_name},

        Thank you for contacting us.
        We have received your message and will respond as soon as possible.

        Best regards,
        Diabetes Prediction Team
        """
        msg_user.attach(MIMEText(body_user, 'plain'))
        server.send_message(msg_user)

        server.quit()
        flash("Your message has been sent successfully!", "success")
        return redirect(url_for('contact'))

    except Exception as e:
        print(e)
        flash("Something went wrong. Please try again.", "danger")
        return redirect(url_for('contact'))

if __name__ == '__main__':
    app.run(debug=True)
