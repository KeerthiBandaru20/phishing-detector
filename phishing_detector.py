# ============================================================
#   PHISHING EMAIL DETECTOR  -  Beginner Friendly Version
#   Tools used: Python + Scikit-learn
# ============================================================
#
#   WHAT THIS SCRIPT DOES (step by step):
#   1. Creates a dataset of phishing and safe emails
#   2. Converts email text into numbers the model understands
#   3. Trains a machine learning model on those numbers
#   4. Tests how accurate the model is
#   5. Shows a confusion matrix (a report card for the model)
#   6. Lets you type your own email text to check it
#
# ============================================================

# STEP 0: Import the tools we need
# Think of these like apps we open before starting work

import re                                                        # helps search for patterns like URLs
from sklearn.feature_extraction.text import TfidfVectorizer     # converts text into numbers
from sklearn.naive_bayes             import MultinomialNB        # the ML model we will train
from sklearn.model_selection         import train_test_split     # splits data into train/test
from sklearn.metrics                 import (accuracy_score,
                                             confusion_matrix,
                                             classification_report)

print("=" * 55)
print("   PHISHING EMAIL DETECTOR")
print("=" * 55)


# ============================================================
#   STEP 1: CREATE THE DATASET
# ============================================================
# A dataset is a list of examples the model learns from.
# Each item has:
#   - the email text  (what the model reads)
#   - a label         (1 = Phishing,  0 = Safe)

emails = [

    # --- PHISHING emails  (label = 1) ---
    # These try to scare or trick you into clicking bad links

    ("URGENT your bank account is suspended click http://fake-bank.tk/login to verify NOW or lose access forever", 1),
    ("Congratulations you WON 5000 dollars claim your prize at http://prize-claim.xyz expires TONIGHT", 1),
    ("Your PayPal account has been LIMITED verify immediately at http://paypa1-secure.ml/verify", 1),
    ("ALERT unusual login detected click http://bit.ly/secure123 to confirm your identity now", 1),
    ("Your Amazon order is SUSPENDED update billing at http://amaz0n-support.tk right away", 1),
    ("Dear customer your password EXPIRES in 24 hours reset now at http://192.168.1.100/reset", 1),
    ("Netflix account will be CANCELLED tonight update payment at http://netf1ix-billing.cf", 1),
    ("IRS TAX REFUND of 3200 dollars is waiting claim at http://irs-refund.ga TODAY", 1),
    ("WINNER you have been chosen get your 1000 dollar gift card at http://free-gifts.win/claim", 1),
    ("Security breach your Apple ID is DISABLED restore at http://apple-id-verify.ru/restore", 1),
    ("ACTION REQUIRED confirm your email or account closes visit http://account-verify.xyz", 1),
    ("Your Dropbox files will be DELETED click http://tinyurl.com/dropbox99 to fix this now", 1),
    ("Bank transfer of 9800 dollars PENDING your approval login at http://secure-transfer.ml", 1),
    ("FINAL NOTICE pay overdue invoice immediately at http://billing-urgent.tk or face legal action", 1),
    ("Your Google account was accessed from Russia secure it now at http://google-protect.ga", 1),
    ("Dear user your account will be terminated verify at http://verify-account.cf/secure now", 1),
    ("FREE iPhone 15 selected winner claim prize at http://iphone-free.win/claim limited time offer", 1),
    ("IMPORTANT your credit card was charged 999 dollars dispute at http://refund-claim.tk/dispute", 1),

    # --- SAFE emails  (label = 0) ---
    # These are normal everyday emails

    ("Hi team the project meeting is scheduled for Thursday at 2pm please review the agenda beforehand", 0),
    ("Your Amazon order has been shipped expected delivery is Friday track your package in your account", 0),
    ("Thank you for subscribing to our newsletter here are this months top articles on technology", 0),
    ("Please find attached the invoice for April services payment is due within 30 days thank you", 0),
    ("Reminder your dentist appointment is tomorrow at 10am please call if you need to reschedule", 0),
    ("The quarterly sales report is ready for review revenue is up 12 percent from last quarter", 0),
    ("Happy birthday from the whole team hope you have a wonderful day filled with joy", 0),
    ("Your flight booking is confirmed departure June 5th at 8 30am check in opens 24 hours before", 0),
    ("Following up on yesterdays discussion I have shared the document in our shared folder for review", 0),
    ("Your password was successfully changed if you did not make this change please contact support", 0),
    ("Join us for the company picnic this Saturday at Riverside Park bring your family along", 0),
    ("New blog post available 5 tips to improve your morning routine click to read on our website", 0),
    ("Your monthly bank statement is ready to view in your online banking portal no action needed", 0),
    ("Meeting notes from Tuesday have been uploaded to the team wiki please add any corrections", 0),
    ("Thank you for your purchase your receipt is attached we hope you enjoy your new product", 0),
    ("The conference schedule is now available sessions start Monday morning registration is open", 0),
    ("Please review the attached proposal and share your feedback by end of week thank you", 0),
    ("Your subscription has been renewed successfully you will be billed on the 1st of next month", 0),
]

print(f"\nDataset created!")
print(f"  Total emails : {len(emails)}")
print(f"  Phishing (1) : {sum(1 for _, label in emails if label == 1)}")
print(f"  Safe     (0) : {sum(1 for _, label in emails if label == 0)}")


# ============================================================
#   STEP 2: SEPARATE TEXT FROM LABELS
# ============================================================
# X = the email texts   (INPUT  - what the model reads)
# y = the labels        (ANSWER - 0=safe, 1=phishing)

X = [email for email, label in emails]
y = [label  for email, label in emails]


# ============================================================
#   STEP 3: SPLIT INTO TRAINING AND TESTING DATA
# ============================================================
# We cannot test on emails the model already saw - that is cheating!
# train_test_split automatically divides our data:
#   - 75% for TRAINING  (model learns patterns from this)
#   - 25% for TESTING   (we check accuracy on brand new emails)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,   # 25% saved for testing
    random_state=42   # same split every run so results are consistent
)

print(f"\nData split:")
print(f"  Training emails : {len(X_train)}")
print(f"  Testing emails  : {len(X_test)}")


# ============================================================
#   STEP 4: CONVERT TEXT INTO NUMBERS  (TF-IDF)
# ============================================================
# Computers cannot read words - only numbers!
# TF-IDF (Term Frequency - Inverse Document Frequency) turns
# each email into a row of numbers.
#
# Example:
#   "click verify urgent" -> [0.0, 0.8, 0.0, 0.6, 0.9, ...]
#
# Words that appear a lot in phishing but rarely in safe emails
# get HIGH scores - that is the key signal!

vectorizer = TfidfVectorizer()           # create the converter
X_train_numbers = vectorizer.fit_transform(X_train)   # learn vocabulary + convert training emails
X_test_numbers  = vectorizer.transform(X_test)        # convert test emails using same vocabulary

print(f"\nText converted to numbers!")
print(f"  Each email is now a row of {X_train_numbers.shape[1]} numbers")
print(f"  (one number per unique word in the whole dataset)")


# ============================================================
#   STEP 5: TRAIN THE MODEL
# ============================================================
# We use Naive Bayes - one of the oldest and best models
# for text classification (it powers real spam filters too!).
#
# How it works in plain English:
#   It calculates the PROBABILITY that a word like "URGENT"
#   or "verify" appears in phishing vs safe emails.
#   Then for a new email it multiplies all those probabilities
#   and picks whichever class (phishing/safe) scores higher.

model = MultinomialNB()                              # create the model
model.fit(X_train_numbers, y_train)                  # TRAIN - show it examples + answers

print("\nModel trained successfully!")


# ============================================================
#   STEP 6: TEST THE MODEL
# ============================================================
# Now we show the model emails it has NEVER seen before
# and check if it classifies them correctly.

predictions = model.predict(X_test_numbers)          # model guesses each test email
accuracy    = accuracy_score(y_test, predictions)    # compare guesses to real answers

print(f"\nModel Accuracy: {accuracy * 100:.1f}%")
print(f"(correctly classified {int(accuracy * len(y_test))} out of {len(y_test)} test emails)")


# ============================================================
#   STEP 7: CONFUSION MATRIX
# ============================================================
# A confusion matrix shows exactly WHERE the model is right or wrong.
#
#                    PREDICTED
#                  Safe  Phishing
#  ACTUAL  Safe  [  TN     FP  ]
#          Phish [  FN     TP  ]
#
#  TN = True Negative   - correctly said SAFE      (good!)
#  TP = True Positive   - correctly said PHISHING   (good!)
#  FP = False Positive  - said phishing but was safe (annoying)
#  FN = False Negative  - said safe but was phishing (dangerous!)

cm = confusion_matrix(y_test, predictions)

print("\n" + "=" * 55)
print("   CONFUSION MATRIX")
print("=" * 55)
print()
print("                  Predicted")
print("                  Safe    Phishing")
print(f"  Actual  Safe  [  {cm[0][0]:2d}       {cm[0][1]:2d}   ]")
print(f"          Phish [  {cm[1][0]:2d}       {cm[1][1]:2d}   ]")
print()
print(f"  True Negatives  (Safe  -> Safe)    : {cm[0][0]}")
print(f"  False Positives (Safe  -> Phishing): {cm[0][1]}")
print(f"  False Negatives (Phish -> Safe)    : {cm[1][0]}  <-- dangerous!")
print(f"  True Positives  (Phish -> Phishing): {cm[1][1]}")


# ============================================================
#   STEP 8: FULL CLASSIFICATION REPORT
# ============================================================
# Precision = of all emails flagged phishing, how many really were?
# Recall    = of all real phishing emails, how many did we catch?
# F1 Score  = balance between precision and recall

print("\n" + "=" * 55)
print("   FULL REPORT")
print("=" * 55)
print(classification_report(y_test, predictions, target_names=["Safe", "Phishing"]))


# ============================================================
#   STEP 9: TOP PHISHING KEYWORDS
# ============================================================
# Which words made the model think an email is phishing?
# We look at which words have the highest phishing probability.

feature_names = vectorizer.get_feature_names_out()   # list of all words
log_probs      = model.feature_log_prob_[1]           # phishing probability per word
top_indices    = log_probs.argsort()[-15:][::-1]      # top 15 highest probability words

print("=" * 55)
print("   TOP 15 PHISHING KEYWORDS  (learned by model)")
print("=" * 55)
for i, idx in enumerate(top_indices, 1):
    print(f"  {i:2}. {feature_names[idx]}")


# ============================================================
#   STEP 10: TRY YOUR OWN EMAIL
# ============================================================
# Type any email text and the model will classify it live!

print("\n" + "=" * 55)
print("   TRY YOUR OWN EMAIL")
print("=" * 55)
print("Type an email text and press Enter to classify it.")
print("Type 'quit' to exit.\n")

while True:
    user_input = input("Email text: ").strip()

    if user_input.lower() in ["quit", "exit", "q", ""]:
        print("Goodbye!")
        break

    # Convert the typed text to numbers using the same vectorizer
    user_vector     = vectorizer.transform([user_input])
    user_prediction = model.predict(user_vector)[0]
    user_proba      = model.predict_proba(user_vector)[0]

    label      = "PHISHING" if user_prediction == 1 else "SAFE"
    confidence = user_proba[user_prediction] * 100

    print(f"\n  Result     : {label}")
    print(f"  Confidence : {confidence:.1f}%")
    print(f"  Safe prob  : {user_proba[0]*100:.1f}%")
    print(f"  Phish prob : {user_proba[1]*100:.1f}%\n")
