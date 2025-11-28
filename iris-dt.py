import mlflow   
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import dagshub
dagshub.init(repo_owner='Sharanch3', repo_name='mlops-dagshub-demo', mlflow=True)


mlflow.set_tracking_uri('https://dagshub.com/Sharanch3/mlops-dagshub-demo.mlflow')

#load data
iris = load_iris()
X = iris.data
y = iris.target

#split data
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

#define the parameters
max_depth = 15


#apply mlflow

mlflow.set_experiment('iris-dt')

with mlflow.start_run():

    dt = DecisionTreeClassifier(max_depth= max_depth)

    dt.fit(X_train, y_train)

    y_pred = dt.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)


    mlflow.log_metric('accuracy', accuracy)

    mlflow.log_param('max_depth', max_depth)
   

    print('accuracy', accuracy)


    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12,6))
    sns.heatmap(cm, annot=True, cmap="RdBu", fmt='d')
    plt.tight_layout()
    
    plt.savefig('cf.png')


    mlflow.log_artifact('cf.png')

    mlflow.log_artifact(__file__)

    mlflow.sklearn.load_model(dt, "decision-tree")

    mlflow.set_tag('author', 'Sharanch')