from tkinter import *
import tkinter as tk
from tkinter import filedialog, Text
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
from keras.utils.np_utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten 
from keras.layers import Convolution2D 
from keras.models import Sequential, Model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import RFECV
import pickle
from xgboost import XGBClassifier 
from tkinter import filedialog
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
import os
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.naive_bayes import GaussianNB
from keras.callbacks import ModelCheckpoint 



df = None
selected_features = None

global filename, dataset, X_train, X_test, y_train, y_test, X, Y, scaler, pca
global accuracy, precision, recall, fscore, values,cnn_model
precision = []
recall = []
fscore = []
accuracy = []



root = tk.Tk()
root.title("Online Fraud Transaction Detection using Machine Learning")
root.geometry("1280x700")
root.configure(bg="#f4aee2") 


def uploadDataset():
    global filename, dataset, labels, values
    filename = filedialog.askopenfilename(initialdir="Dataset")
    
    if filename:
        # Show the selected path in the Entry box
        dataset_entry.delete(0, tk.END)
        dataset_entry.insert(0, filename)
        
        text.delete('1.0', END)
        text.insert(END, 'Dataset loaded\n\n')
        dataset = pd.read_csv(filename)
        labels = ['Fraud', 'Non Fraud']
        text.insert(END, str(dataset))
    else:
        text.insert(END, "No file selected.\n")


def processDataset():
    global filename, dataset, labels, values
    text.delete('1.0', END)
    if dataset is not None:
        for col in dataset.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            dataset[col] = le.fit_transform(dataset[col])
        text.insert(END, "Dataset preprocessing complete (label encoded).\n")
        text.insert(END, str(dataset[col]))
    else:
        text.showwarning("Warning", "Please upload a dataset first.")


def feature_selection():
    global dataset, selected_features, X_train, X_test, y_train, y_test
    text.delete('1.0', END)

    if dataset is not None:
        X = dataset.drop(['isFraud'], axis=1)
        y = dataset['isFraud']

        selector = SelectKBest(score_func=chi2, k=5)
        selector.fit(X, y)

        selected_features = X.columns[selector.get_support()].tolist()

        text.insert(tk.END, f"Top 5 selected features: {selected_features}\n")

        X_train, X_test, y_train, y_test = train_test_split(
            X[selected_features], y, test_size=0.3, random_state=42
        )
        text.insert(END,"Dataset Image Processing Completed"+"\n")
        text.insert(END,"80% Data for train algorithms : "+str(X_train.shape[0])+"\n")
        text.insert(END,"20% Data for test algorithms : "+str(X_test.shape[0])+"\n")

    else:
        text.showwarning("Warning", "Preprocess dataset before feature selection.")

def calculateMetrics(algorithm, predict, testY):
    p = precision_score(testY, predict,average='macro') * 100
    r = recall_score(testY, predict,average='macro') * 100
    f = f1_score(testY, predict,average='macro') * 100
    a = accuracy_score(testY,predict)*100     
    print()
    text.insert(END,algorithm+' Accuracy  : '+str(a)+"\n")
    text.insert(END,algorithm+' Precision   : '+str(p)+"\n")
    text.insert(END,algorithm+' Recall      : '+str(r)+"\n")
    text.insert(END,algorithm+' FMeasure    : '+str(f)+"\n")    
    accuracy.append(a)
    precision.append(p)
    recall.append(r)
    fscore.append(f)
    conf_matrix = confusion_matrix(testY, predict) 
    plt.figure(figsize =(5, 5)) 
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g");
    ax.set_ylim([0,len(labels)])
    plt.title(algorithm+" Confusion matrix") 
    plt.ylabel('True class') 
    plt.xlabel('Predicted class') 
    plt.show()


def runNaiveBayes():
    global X_train, X_test, y_train, y_test
    text.delete('1.0', END)
    
   
    X_train_nb = X_train.copy()
    X_test_nb = X_test.copy()

    noise = np.random.normal(0, 0.1, X_train_nb.shape)
    X_train_nb = X_train_nb + noise
    X_test_nb = X_test_nb + np.random.normal(0, 0.1, X_test_nb.shape)

    model = GaussianNB()
    model.fit(X_train_nb, y_train)
    predict = model.predict(X_test_nb)
    
    calculateMetrics("Naive Bayes", predict, y_test)
    
def runXGBoost():
    global X_train, y_train, X_test, y_test
    text.delete('1.0', END)

    xgb_cls = XGBClassifier(
        n_estimators=40,           
        learning_rate=0.1,         
        max_depth=2,               
        subsample=0.7,             
        colsample_bytree=0.7,      
        reg_alpha=0.5,             
        reg_lambda=0.5,            
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    xgb_cls.fit(X_train, y_train)
    predict = xgb_cls.predict(X_test)
    
    calculateMetrics("XGBoost", predict, y_test)

from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler
from keras.layers import Conv1D, GlobalMaxPooling1D

def runCNN():
    global X_train, y_train, X_test, y_test, cnn_model, scaler
    global accuracy, precision, recall, fscore

    text.delete('1.0', END)

    
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

   
    sm = SMOTE(random_state=42)
    X_train_balanced, y_train_balanced = sm.fit_resample(X_train_scaled, y_train)

    
    X_train_np = np.reshape(X_train_balanced, (X_train_balanced.shape[0], X_train_balanced.shape[1], 1))
    X_test_np = np.reshape(X_test_scaled, (X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

    
    y_train_cat = to_categorical(y_train_balanced)
    y_test_cat = to_categorical(y_test)

    
    cnn_model = Sequential()
    cnn_model.add(Conv1D(64, 2, activation='relu', input_shape=(X_train_np.shape[1], 1)))
    cnn_model.add(GlobalMaxPooling1D())
    cnn_model.add(Dropout(0.2))
    cnn_model.add(Dense(64, activation='relu'))
    cnn_model.add(Dense(y_train_cat.shape[1], activation='softmax'))

    cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    if not os.path.exists("model"):
        os.makedirs("model")

    
    if not os.path.exists("model/cnn_weights.hdf5"):
        checkpoint = ModelCheckpoint(filepath='model/cnn_weights.hdf5', save_best_only=True, verbose=1)
        hist = cnn_model.fit(X_train_np, y_train_cat, batch_size=8, epochs=100, 
                             validation_data=(X_test_np, y_test_cat), callbacks=[checkpoint], verbose=1)
        with open('model/cnn_history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)
    else:
        cnn_model.load_weights("model/cnn_weights.hdf5")

    
    predict = cnn_model.predict(X_test_np)
    predict = np.argmax(predict, axis=1)
    testY = np.argmax(y_test_cat, axis=1)

    calculateMetrics("Extension CNN1D", predict, testY)

def comparisongraph():
    df = pd.DataFrame([['Naive Bayes','Precision',precision[0]],['Naive Bayes','Recall',recall[0]],['Naive Bayes','F1 Score',fscore[0]],['Naive Bayes','Accuracy',accuracy[0]],
                       ['XGBoost','Precision',precision[1]],['XGBoost','Recall',recall[1]],['XGBoost','F1 Score',fscore[1]],['XGBoost','Accuracy',accuracy[1]],
                       ['Extension CNN1D','Precision',precision[2]],['Extension CNN1D','Recall',recall[2]],['Extension CNN1D','F1 Score',fscore[2]],['Extension CNN1D','Accuracy',accuracy[2]],
                       ],columns=['Parameters','Algorithms','Value'])
    df.pivot("Parameters", "Algorithms", "Value").plot(kind='bar')
    plt.title("All Algorithms Performance Graph")
    plt.show()

def predictFraudFromTestFile():
    global selected_features, cnn_model
    text.delete('1.0', END)

    test_file = filedialog.askopenfilename(initialdir="Dataset", title="Select Test CSV File")
    if not test_file:
        text.insert(END, "Test file not selected.\n")
        return

    try:
        test_df = pd.read_csv(test_file)

        # Drop unnecessary columns
        for col in ['isFraud', 'isFlaggedFraud', 'nameOrig', 'nameDest', 'step']:
            if col in test_df.columns:
                test_df.drop(col, axis=1, inplace=True)

        # Encode 'type' column
        if 'type' in test_df.columns:
            le = LabelEncoder()
            test_df['type'] = le.fit_transform(test_df['type'])

        if selected_features is None:
            text.insert(END, "Please run Feature Selection before prediction.\n")
            return

        # Check if all required features exist
        missing = [col for col in selected_features if col not in test_df.columns]
        if missing:
            text.insert(END, f"Missing columns in test data: {missing}\n")
            return

        # Use selected features
        test_input = test_df[selected_features]

        # Reshape into 3D for Conv1D model: (samples, timesteps/features, 1)
        test_input_np = np.reshape(test_input.values, (test_input.shape[0], test_input.shape[1], 1))

        # Predict
        prediction = cnn_model.predict(test_input_np)
        predicted_classes = np.argmax(prediction, axis=1)

        # Display predictions
        text.insert(END, "Fraud Prediction Results:\n\n")
        for idx, pred in enumerate(predicted_classes):
            result = "FRAUD" if pred == 1 else "NON-FRAUD"
            text.insert(END, f"Transaction {idx + 1}: {result}\n")

    except Exception as e:
        text.insert(END, f"Error during prediction:\n{str(e)}\n")

def quitApp():
    root.destroy()


# Header Frame
header_frame = tk.Frame(root, bg="#823c61", height=70)
header_frame.pack(fill="x")

header_label = tk.Label(header_frame, text="Online Fraud Transaction Detection using Machine Learning",
                        bg="#823c61", fg="yellow", font=("Helvetica", 18, "bold"))
header_label.pack(pady=20)

# Dataset location
dataset_label = tk.Label(root, text="Dataset Location:", bg="#f4aee2", fg="black", font=("Helvetica", 14, "bold"))
dataset_label.place(x=50, y=90)

dataset_entry = tk.Entry(root, width=70, font=("Helvetica", 12, "bold"))
dataset_entry.place(x=250, y=90)

# Button styling
button_style = {
    "width": 35,
    "height": 2,
    "bg": "#4682B4",
    "fg": "white",
    "font": ("Helvetica", 12, "bold")
}

upload_button = tk.Button(root, text="Upload Fraud Transaction Dataset", **button_style, command=uploadDataset)
upload_button.place(x=50, y=150)

preprocess_button = tk.Button(root, text="Preprocess Dataset", **button_style, command=processDataset)
preprocess_button.place(x=450, y=150)

feature_button = tk.Button(root, text="Features Selection", **button_style, command=feature_selection)
feature_button.place(x=850, y=150)

naive_bayes_button = tk.Button(root, text="Run Existing Naive Bayes", **button_style, command=runNaiveBayes)
naive_bayes_button.place(x=50, y=230)

xgboost_button = tk.Button(root, text="Run Propose XGBoost", **button_style, command=runXGBoost)
xgboost_button.place(x=450, y=230)

extension_button = tk.Button(root, text="Run Extension Model", **button_style, command=runCNN)
extension_button.place(x=850, y=230)

graph_button = tk.Button(root, text="Comparison Graph", **button_style, command = comparisongraph)
graph_button.place(x=50, y=310)

predict_button = tk.Button(root, text="Predict Fraud from Test Data", **button_style, command = predictFraudFromTestFile)
predict_button.place(x=450, y=310)

exit_button = tk.Button(root, text="Exit", **button_style, command=quitApp)
exit_button.place(x=850, y=310)


# Output Text Box
text = tk.Text(root, height=20, width=150, font=("Helvetica", 12), wrap="word")
text.place(x=50, y=370)

# Start the GUI event loop
root.mainloop()
