🛡️ SpamGuard AI – Spam Email Classifier

\<p align="center">   \<strong>An intelligent spam detection application powered by Machine Learning.\</strong> \</p>

\<p align="center">   \<a href="[https://spamguard-ai-5ytf.onrender.com](https://spamguard-ai-5ytf.onrender.com)">🌐 Live Demo\</a> |   \<a href="[https://github.com/Rahulcec231295/SpamGuard-AI](https://github.com/Rahulcec231295/SpamGuard-AI)">💻 GitHub Repository\</a> \</p>

---

📌 About the Project

SpamGuard AI is a machine learning-based web application designed to identify whether a text message is **Spam** or **Not Spam (Ham)**.

The application uses Natural Language Processing (NLP) techniques and a Multinomial Naive Bayes classifier to analyze text and predict its category.

✨ Features

- Spam and Ham message detection.
- Machine Learning-based predictions.
- Confidence score for predictions.
- Explanation of prediction results.
- Prediction history stored using SQLite.
- User-friendly web interface.
- Responsive design.

🛠️ Technologies Used

| Technology              | Purpose                  |
| ----------------------- | ------------------------ |
| Python                  | Backend development      |
| Flask                   | Web framework            |
| Scikit-learn            | Machine Learning         |
| TF-IDF                  | Text feature extraction  |
| Multinomial Naive Bayes | Classification algorithm |
| HTML                    | Frontend structure       |
| CSS                     | Styling and design       |
| JavaScript              | Frontend interactions    |
| SQLite                  | Database                 |

⚙️ How It Works

1. User enters a message into the application.
2. Text preprocessing is performed.
3. TF-IDF converts text into numerical features.
4. The trained Naive Bayes model predicts the category.
5. The application displays the prediction and confidence score.

📊 Dataset

This project uses the "UCI SMS Spam Collection" dataset as a sample dataset for spam-message classification.

*Note: The current model classifies text messages; it does not directly connect to Gmail or access users' email inboxes.*

🚀 Live Application

Try the application here:

👉 [https://spamguard-ai-5ytf.onrender.com](https://spamguard-ai-5ytf.onrender.com)

👨‍💻 Developer

 "Rahul"

Computer Science Engineering Student
Chandigarh Engineering College, Landran

- GitHub: [https://github.com/Rahulcec231295](https://github.com/Rahulcec231295)
- LinkedIn: [https://www.linkedin.com/in/rahul-396199308](https://www.linkedin.com/in/rahul-396199308)
- Portfolio: [https://rahulcec231295.github.io/Rahul-Portfolio/](https://rahulcec231295.github.io/Rahul-Portfolio/)

---

⭐ If you find this project interesting, consider giving it a star!

🖥️ Project Screenshots

 Homepage
![SpamGuard AI Homepage](./home.png)

 Prediction Result
![SpamGuard AI Prediction Result](./prediction-result.png)
