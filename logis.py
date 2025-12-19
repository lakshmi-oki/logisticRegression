import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
classification_report
from sklearn.pipeline import Pipeline




data = pd.DataFrame({
    "text":[
        "Win a free iPhone now!!!Click this link"
        "Your invoice for last month is attached",
        "Lowest prices on meds,limited offer",
        "Team meeting moved to 4pm today",
        "Claim your lottary prize immediately",
        "Project status:approved by client",
        "Exclusive credit card offer just for you",
        "Dinner plans for tonight?",
        "congradulations!You've been selected"
        "Reminder:sumit the assignment"
        ""
    ],
"label": [1,0,1,0,1,0,1,0,1,0] # 1 = spam, 0 = not spam
})


#step 2: split the data
X_train,x_test,y_tain,y_test = train_test_split(data["text"],data["label"], test_size=0.3,random_state =42)

#step 3: Building a pipeline
pipeline = pipeline([{}])