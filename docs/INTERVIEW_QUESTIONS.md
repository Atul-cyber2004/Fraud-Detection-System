# Interview Questions & Answers — Fraud Detection System

Every answer is written so a complete beginner can understand it. No jargon without explanation. Think of it as explaining to a smart friend who has never done ML.

---

## 1. Architecture & System Design

**Q: What does this system do in simple terms?**

A: Imagine you swipe your credit card at a store. In the 2 seconds before the payment goes through, this system checks: "Does this look like fraud?" It looks at things like how much you're spending, where you are, how many times you've used your card today, and whether this purchase looks normal for you. It gives a score from 0 (definitely legit) to 1 (definitely fraud). If the score is high enough, it blocks the transaction instantly. If it's medium, it sends it to a human to review. If it's low, it approves it. All of this happens in about 8 milliseconds — faster than you can blink.

**Q: Walk me through how data flows in the system.**

A: Step by step:
1. A transaction arrives as a JSON message (like a text file with fields: card number, amount, merchant, location, time).
2. The **Feature Engine** takes that raw transaction and calculates 18 "features" — things like "how many times has this card been used in the last hour?" or "how far is this store from where the cardholder lives?"
3. These 18 numbers get fed into the **XGBoost model** (a type of machine learning algorithm). The model outputs a single number: the fraud probability (0 to 1).
4. The **Decision Logic** looks at that probability: above 0.50 → BLOCK, between 0.30 and 0.50 → REVIEW, below 0.30 → APPROVE.
5. The decision is sent back to the payment system AND saved in a **database** so we can track everything.
6. The **Streamlit dashboard** reads from that database to show charts and alerts in real time.

**Q: Why did you use FastAPI?**

A: FastAPI is a Python web framework — it lets us create a URL (like `http://server/api/v1/score`) that other systems can send data to. We chose it over Flask (another Python framework) because:
- It's faster — it uses "async" processing, meaning it can handle many requests at once without waiting.
- It auto-generates documentation — go to `/docs` and you see a nice interactive page to test the API.
- It validates input automatically — if someone sends bad data (like a missing card number), it rejects it with a helpful error message instead of crashing.

**Q: What is an API?**

A: API stands for "Application Programming Interface." Think of it like a restaurant menu. The menu tells you what you can order (endpoints), what information you need to provide (parameters), and what you'll get back (response). Our API has a "menu item" called `/api/v1/score` — you send it a transaction, and it sends back a fraud decision.

**Q: What does "latency" mean and why is 8ms good?**

A: Latency is the time between sending a request and getting a response. 8 milliseconds means the model decides in 8 thousandths of a second. When you swipe your card, the total allowed time for fraud checking is usually under 100ms. Our 8ms gives plenty of room for network travel time and other processing. If latency went above 50ms, customers would notice a delay at checkout.

**Q: Why SQLite instead of a "real" database?**

A: SQLite is a database that lives in a single file on your computer — no server to install, no passwords to configure. We use it so anyone can download this project and run it immediately without installing PostgreSQL (the "real" database). In a real bank, you'd use PostgreSQL because it handles thousands of users writing data at the same time. SQLite can't do that — it's a one-person-at-a-time database. Think of SQLite as a notebook and PostgreSQL as a filing cabinet with multiple drawers that many people can access at once.

**Q: How would this handle millions of transactions?**

A: Right now it's one server. To handle millions of transactions per second, you'd:
1. Run multiple copies of the API behind a "load balancer" (a traffic cop that distributes requests evenly).
2. Replace the in-memory feature cache with Redis (a super-fast shared cache that all copies can read from).
3. Use a message queue like Kafka (a highway for data) so transactions flow in without overwhelming any single server.
4. Optimize the model itself to run even faster using ONNX Runtime (a speed-optimized model format).

**Q: What is Docker and why is it in this project?**

A: Docker packages your application into a "container" — think of it as a shipping container for software. Everything your app needs (Python, libraries, the model file) is packed inside. Anyone can run that container on any computer and it works identically, regardless of their operating system. Our `docker-compose.yml` defines 4 containers: the database, the ML experiment tracker, the scoring API, and the dashboard. You type one command and everything starts.

---

## 2. Machine Learning & Modeling

**Q: What is XGBoost and why did you choose it?**

A: XGBoost stands for "eXtreme Gradient Boosting." Imagine you have a team of simple decision-makers (like "if amount > $500, that's suspicious"). Each one is weak on its own, but XGBoost trains them one after another — each new one focuses on fixing the mistakes of the previous ones. After 300 rounds, the team is incredibly accurate. We chose it because:
- It's the best algorithm for structured/tabular data (rows and columns, like a spreadsheet). 
- It's fast — scoring takes 8ms.
- The model file is only ~2MB — tiny compared to deep learning models.
- It handles our problem (99.4% legit, 0.6% fraud) well with a built-in setting called `scale_pos_weight`.

**Q: Why not use deep learning / neural networks?**

A: Deep learning is amazing for images (recognizing faces), text (ChatGPT), and audio. But for spreadsheet-like data with 18 columns, XGBoost consistently wins. It's like using a screwdriver vs a power drill — the drill is more powerful, but for a simple screw, the screwdriver is faster, cheaper, and gets the job done. Our XGBoost achieved 0.9988 AUC-ROC — there's barely any room for a neural network to improve on that.

**Q: What is "class imbalance" and why is it a problem?**

A: In our data, only 0.58% of transactions are fraud. That means out of every 1,000 transactions, only 6 are fraud and 994 are legit. If the model just predicted "not fraud" for everything, it would be right 99.4% of the time — but it would miss ALL the fraud. That's useless.

It's like a smoke detector that never goes off — technically it's "correct" 99.9% of the time (most of the time there IS no fire), but it's worthless because it fails at the one thing it's supposed to do.

**Q: How do you fix class imbalance?**

A: Three techniques:
1. **SMOTE** (for Logistic Regression) — creates fake fraud examples by mixing existing fraud transactions. If you have 6 fraud examples, SMOTE might create 994 more by blending them, so the model sees 50/50 fraud vs legit during training.
2. **scale_pos_weight** (for XGBoost) — tells the model "every fraud example counts 172 times more than a legit example." It's like telling a student "this question is worth 172 points instead of 1" — they'll pay way more attention to it.
3. **Threshold tuning** — instead of calling anything above 50% "fraud," we lower the bar to 30% for review. This catches more borderline cases.

**Q: What are AUC-ROC and AUC-PR? Explain like I'm five.**

A: Imagine you're a bouncer at a club. Some people have fake IDs (fraud) and most have real IDs (legit).

**AUC-ROC** asks: "If I pick one person with a fake ID and one with a real ID at random, how often would you correctly say which is which?" Our score of 0.9988 means 99.88% of the time — nearly perfect.

**AUC-PR** (Precision-Recall) asks a harder question: "Of all the people you kicked out, how many actually had fake IDs? And of all the people with fake IDs, how many did you catch?" This is harder because fake IDs are rare — you might kick out 100 people but only 48 had fake IDs (the other 52 were mistakes). Our PR-AUC of 0.9521 means we're very good at this, even though it's a harder test.

**PR-AUC matters more for fraud** because fraud is rare. AUC-ROC can look great even if the model is lazy — PR-AUC exposes weaknesses.

**Q: What do precision and recall mean?**

A: Using our actual numbers (at threshold 0.50):
- **Precision = 48.1%** → Of every 100 transactions we BLOCKED, 48 were actually fraud and 52 were legitimate customers we incorrectly blocked. Those 52 are "false positives" — angry customers whose cards were wrongly frozen.
- **Recall = 97.0%** → Of every 100 actual fraud transactions, we caught 97 and missed 3. Those 3 are "false negatives" — fraud that slipped through.

There's always a trade-off. If we block more aggressively (lower threshold), we catch more fraud (higher recall) but also block more innocent customers (lower precision).

**Q: Why is accuracy misleading here?**

A: If our model just said "not fraud" for every single transaction, it would be right 99.4% of the time. That's 99.4% accuracy! Sounds amazing, right? But it caught zero fraud — completely useless.

Accuracy treats all mistakes equally. But in fraud detection, missing a $500 fraud transaction is way worse than wrongly blocking a $20 grocery purchase. That's why we use precision, recall, and F1 instead.

**Q: What is the F1 score?**

A: F1 is the "average" of precision and recall (technically the harmonic mean). It punishes you if either one is bad. If precision is 100% but recall is 0%, F1 is 0 — not 50%. It forces you to be good at both catching fraud AND not blocking innocent people.

Our best F1 is 0.839 at threshold 0.90 — meaning 75.8% precision and 93.9% recall, a solid balance.

**Q: What is Isolation Forest and why include it?**

A: Imagine you're playing "spot the odd one out" in a crowd. Normal people cluster together (similar behavior), but a weirdo stands alone. Isolation Forest works this way — it draws random lines through the data and counts how many lines it takes to isolate a point. Normal transactions need many lines (they're in a dense crowd). Fraudulent transactions need few lines (they're outliers).

The key difference: XGBoost needs labelled data ("this was fraud, this wasn't"). Isolation Forest doesn't need labels at all — it just finds things that look "weird." This means it can catch NEW types of fraud that the labelled training data didn't include.

**Q: What are the three models and why three?**

A: 
| Model | Role | Why we need it |
|---|---|---|
| **XGBoost** | Main decision-maker | Highest accuracy (AUC-ROC 0.9988). Makes the actual BLOCK/REVIEW/APPROVE call. |
| **Logistic Regression** | Baseline / explainability | Much simpler. If a regulator asks "why did you block this?", LR gives a clear linear answer: "amount contributed 40%, distance contributed 30%..." XGBoost is a black box. |
| **Isolation Forest** | Catches unknown threats | Doesn't use fraud labels. Finds "weird" transactions that XGBoost hasn't been trained on — like a brand new type of attack. |

Think of it as: XGBoost is your experienced detective. LR is the by-the-book lawyer. Isolation Forest is the security camera that notices someone acting strangely even if they haven't been identified as a criminal yet.

---

## 3. Feature Engineering

**Q: What is a "feature" in machine learning?**

A: A feature is a piece of information the model uses to make a decision. The raw transaction says "card 4111, $985.50, merchant XYZ, lat/long coordinates, 2pm Tuesday." But the model can't use raw data well. We transform it into useful signals:

- "Is $985.50 unusually large for this card?" → `amt_zscore_24h`
- "How far is this merchant from where the cardholder lives?" → `distance_km`
- "How many times has this card been used in the last hour?" → `txn_count_1h`

These transformed signals are "features." We have 18 of them.

**Q: Explain each of the 18 features simply.**

A:
| Feature | Plain English | Why it catches fraud |
|---|---|---|
| `amount` | How much money this transaction is for | Fraudsters often make large purchases to max out a stolen card |
| `hour_of_day` | What hour of the day (0-23) | Fraud peaks at 2-4am when cardholders are asleep |
| `day_of_week` | Monday=0 through Sunday=6 | Weekend vs weekday spending patterns differ |
| `is_weekend` | Is it Saturday or Sunday? (0 or 1) | Same as above, simplified |
| `category_encoded` | Type of store (grocery=0, gas=1, online shopping=5, travel=12) | Online purchases and travel have higher fraud rates |
| `distance_km` | Distance between cardholder's home and the merchant | Card used 3,000km from home? Very suspicious. |
| `txn_count_1h` | Number of transactions in the last 1 hour | 20 transactions in an hour = bot testing a stolen card |
| `txn_count_6h` | Number of transactions in the last 6 hours | Catching a "shopping spree" by a thief |
| `txn_count_24h` | Number of transactions in the last 24 hours | Daily velocity check |
| `total_spend_1h` | Total $ spent in the last hour | Sudden spending burst |
| `total_spend_6h` | Total $ spent in the last 6 hours | Afternoon spree detection |
| `total_spend_24h` | Total $ spent in the last 24 hours | Daily spending cap detection |
| `avg_spend_24h` | Average transaction size over 24 hours | Is each purchase getting bigger? |
| `time_since_last_txn_seconds` | Seconds since the last transaction on this card | 3 seconds between purchases = bot, not a human |
| `amt_zscore_24h` | How "unusual" this amount is compared to the card's recent average (measured in standard deviations) | Card normally spends $20-50, suddenly $2,000? Z-score = 40 (extremely unusual) |
| `amount_to_median_ratio` | This amount ÷ the card's typical amount | 10x the normal amount is suspicious |
| `unique_merchants_24h` | How many different stores in 24 hours | Fraudsters test stolen cards at many different merchants |
| `unique_categories_24h` | How many different types of stores in 24 hours | Gas station + electronics + jewelry + airline in one day? Suspicious |

**Q: What is the difference between "batch" and "real-time" feature computation?**

A: 
- **Batch** = computing features for millions of rows at once (during training). We use Pandas to process the entire CSV file. It's like grading all exam papers at once.
- **Real-time** = computing features for ONE transaction as it arrives (during scoring). We keep a small memory cache of each card's recent transactions and compute features on the fly. It's like grading one paper the moment a student submits it.

Both produce the same 18 features. The methods are different because processing one row needs to be fast (< 2ms), while processing a million rows needs to be memory-efficient.

**Q: What is "haversine distance" and why does it matter?**

A: Earth is a sphere (roughly). If you want the distance between two points on a sphere, you can't just use a ruler on a flat map — that gives wrong answers for large distances. The haversine formula calculates the actual curved-surface distance.

We use it to compute how far the merchant is from the cardholder's home. If you live in New York and your card is used in a store in Los Angeles (3,944 km away), that's a huge red flag. This one feature is one of the strongest fraud signals in our model.

**Q: What happens when a brand new card has no history?**

A: All the rolling features (velocity, spend totals, z-scores) come back as zero because there's no history to compute them from. The model still has the static features (amount, hour, distance, category) to work with. In practice, the model is slightly more cautious with new cards. If we wanted to handle this better, we could add a "card_age_days" feature or flag first-use transactions for mandatory human review.

---

## 4. Threshold Tuning & Business Impact

**Q: What are the thresholds and what do they do?**

A: The model outputs a probability from 0 to 1. The thresholds are the "lines in the sand" that turn that number into an action:
- **Block threshold = 0.50**: probability ≥ 0.50 → instantly decline the transaction
- **Review threshold = 0.30**: probability between 0.30 and 0.50 → send to a human analyst to investigate
- Below 0.30 → automatically approve

Think of it like a temperature alarm. If the temperature is above 100°F (block threshold), the alarm screams. Between 90-100°F (review threshold), it sends a warning. Below 90°F, everything is fine.

**Q: Show me the actual numbers at different thresholds.**

A: Here's what happens to our 555,719 test transactions at each threshold:

| Threshold | Precision | Recall | F1 | Transactions Blocked | Fraud Missed | False Alarms |
|---|---|---|---|---|---|---|
| 0.30 | 37.3% | 97.4% | 53.9% | 5,609 | 55 | 3,519 |
| 0.50 | 48.1% | 97.0% | 64.3% | 4,322 | 65 | 2,242 |
| 0.70 | 59.8% | 95.9% | 73.7% | 3,439 | 88 | 1,382 |
| 0.80 | 67.0% | 95.0% | 78.6% | 3,040 | 107 | 1,002 |
| 0.90 | 75.8% | 93.9% | 83.9% | 2,656 | 132 | 643 |

Reading the 0.80 row: "If we only block transactions scoring ≥ 0.80, we block 3,040 transactions. 67% of those are actual fraud (2,038 caught) and 33% are mistakes (1,002 innocent customers blocked). We miss 107 fraud transactions that scored between 0.50-0.80."

**Q: If a bank wants to minimize customer complaints, what changes?**

A: Raise the block threshold from 0.50 to 0.80 or 0.90. At 0.90, false alarms drop from 2,242 to 643 — that's 1,600 fewer angry phone calls to customer service. The price: 67 more frauds slip through (132 missed vs 65). Whether that trade-off is worth it depends on how much each missed fraud costs vs each angry customer call.

**Q: What is the "cost" of a wrong decision?**

A: 
- **False negative** (missed fraud): The cardholder loses the transaction amount (~$500 average) plus the bank pays chargeback fees (~$25). Total: ~$525 per missed fraud.
- **False positive** (blocked a legit transaction): The customer is annoyed, calls customer service (~$10 cost), and might switch banks. The merchant loses the sale (~$50-100). Total: ~$75 per false block.

A missed fraud costs about 7x more than a false block. That's why we set the default threshold at 0.50 (favoring recall over precision) rather than 0.90 (favoring precision).

---

## 5. Data Drift & Monitoring

**Q: What is "data drift" in simple terms?**

A: Your model learned patterns from the past. Data drift means the present doesn't look like the past anymore.

Example: The model learned that fraud transactions average $800. But inflation happens, and now normal purchases average $800 too. The model starts flagging normal purchases as fraud because it thinks "$800 = suspicious" — but that rule is outdated.

Another example: A new merchant category (crypto exchanges) appears that didn't exist in the training data. The model has no idea what to do with it.

Data drift is the #1 reason ML models silently fail in production. The model doesn't crash — it just quietly gets worse.

**Q: How do you detect drift?**

A: Two statistical tests:

1. **KS Test (Kolmogorov-Smirnov)**: Imagine you line up all training amounts on one ruler and all production amounts on another ruler. The KS test measures the biggest gap between the two. If the gap is small, the distributions are similar. If it's large (p-value < 0.01), the data has shifted.

2. **PSI (Population Stability Index)**: Split the data into 10 buckets (like $0-50, $50-100, $100-200, etc.). Count what percentage falls in each bucket for training data vs production data. If the percentages shift a lot, the population changed. PSI > 0.2 = significant shift.

**Q: What was the "Alert Rate Shift" warning on the dashboard?**

A: That was a false alarm. Our system checks: "Are we blocking the same percentage of transactions as expected?" The default expected rate was 5% (a generic assumption). But our precise XGBoost model only blocks about 1%. The system saw the gap (1% vs 5%) and flagged it. We fixed the baseline to 1% and the warning went away. It was like a thermostat set to expect 70°F in a room that's always 65°F — the thermostat isn't broken, the expectation was just wrong.

---

## 6. MLOps & Production

**Q: What is MLOps?**

A: MLOps is "DevOps for machine learning." Just like DevOps handles deploying and monitoring regular software, MLOps handles deploying and monitoring ML models. It answers questions like:
- How do I track which model version is in production?
- How do I retrain when performance drops?
- How do I roll back if a new model is worse?
- How do I know the model is still working correctly?

**Q: What is MLflow?**

A: MLflow is like a lab notebook for ML experiments. Every time you train a model, MLflow records: what data you used, what settings (hyperparameters) you chose, what metrics you got, and saves the model file. Without it, after 50 training runs, you'd have no idea which combination of settings produced your best model.

**Q: How does retraining work?**

A: A GitHub Actions workflow (automated script) runs every Sunday at 2am:
1. Check if drift was detected → if no, skip
2. Download fresh training data
3. Run the training script (trains all 3 models)
4. Run tests to make sure the new model isn't broken
5. Save the new model files
6. If a human approves, deploy the new model

**Q: How do you roll back a bad model?**

A: Every model is saved as a file with a timestamp in its name (like `xgb_20261202_130642_model.joblib`). To roll back, you just change `feature_meta.json` to point to the previous version and restart the API. Total time: under 1 minute. The old model files are always kept on disk.

---

## 7. Coding & Implementation

**Q: What is the RealtimeFeatureEngine?**

A: It's a Python class that keeps a "memory" of recent transactions per card. When a new transaction arrives, it:
1. Looks up this card's history (stored in a Python dictionary)
2. Filters to the last 1h, 6h, and 24h
3. Counts transactions, sums amounts, computes averages
4. Calculates distance from card home to merchant
5. Stores this new transaction in the history
6. Returns all 18 features

The whole process takes < 2ms. The history is automatically pruned — anything older than 48 hours is deleted to save memory.

**Q: Why 31 tests? What do they cover?**

A: 
- **11 feature tests**: Does haversine give the right distance? Do rolling windows produce correct counts? Are there NaN values?
- **8 model tests**: Can we train a model and get better-than-random results? Do metrics compute correctly?
- **6 synthetic generator tests**: Does it produce valid transactions? Do timestamps increase? Does fraud spike injection work?
- **6 drift tests**: Does the KS test detect shifted distributions? Does PSI work correctly?

The goal: if any code change breaks the feature pipeline, model training, or monitoring, the tests catch it before it reaches production.

---

## 8. Tricky / Curveball Questions

**Q: What if fraudsters learn how your model works and adapt?**

A: This is a real problem called "adversarial drift." If fraudsters know we flag distant transactions, they'll find ways to fake nearby locations. Our defenses:
1. Retrain frequently with the latest fraud patterns
2. The Isolation Forest catches anomalies regardless of specific rules
3. Add features fraudsters can't easily control (device fingerprint, typing speed)
4. Never publish which features matter most

It's an arms race. The model must evolve faster than the attackers.

**Q: "Your model blocked my legitimate $2,000 purchase!" How do you respond?**

A: 
1. Look up the transaction in the predictions table — check which features triggered the flag
2. Explain: "Your card normally spends $50-100. A $2,000 purchase at a store 2,000km from home at 3am triggered three red flags: unusual amount (z-score = 15), high distance, and late-night timing."
3. If this customer regularly makes such purchases, adjust their profile or add a whitelist
4. Document the false positive — every one is feedback for model improvement

**Q: What would you do differently if you rebuilt this?**

A: 
1. Add SHAP explanations — for every prediction, show exactly which features pushed it toward fraud
2. Use a proper feature store (like Feast) instead of an in-memory dictionary
3. Add Kafka for streaming instead of replaying CSVs
4. Build a feedback loop — when chargebacks arrive 30-90 days later, automatically use them to retrain
5. Use ONNX Runtime to cut inference from 8ms to under 1ms

**Q: How do you handle personally identifiable information (PII)?**

A: Card numbers should be tokenized (replaced with a consistent hash) so we can still group transactions by card without storing the actual number. Names and addresses aren't used in features and shouldn't be stored long-term. The features_json in our database stores derived values (amounts, distances, counts), not raw PII. For GDPR compliance, we'd add automatic deletion of prediction logs after 90 days.

**Q: What about the almost-too-good AUC-ROC of 0.9988?**

A: We did a full leakage audit. The result: **no critical leakage**, but the high score is partly because the Sparkov dataset is **synthetic** (computer-generated). The fraud patterns were programmed in — high amounts, distant locations, late-night timing, specific categories. These patterns are cleaner and more learnable than real-world fraud. Real fraud detection typically achieves AUC-ROC 0.95-0.98. Our number is legitimate for this dataset — it would be lower on real bank data where fraud patterns are noisier and more adversarial.

We also confirmed:
- ✅ SMOTE applied after train/test split (no leakage)
- ✅ Scaler fit on training data only (no leakage)
- ✅ No target-derived features (is_fraud never used as input)
- ✅ Proper temporal split (train: 2019-2020, test: 2020 later period)
