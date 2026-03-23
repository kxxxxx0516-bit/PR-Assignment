clear;
% 1) Load data
data = readtable('stroke_data.csv');
columnName = data.Properties.VariableNames;

% 2) Split training and test into 80:20 
cv = cvpartition(size(data,1), 'HoldOut', 0.3);
dataXTrain = data(training(cv), :);
dataXTest = data(test(cv), :);

% 3) Fill the missing values with linear regression
dataXTrain.bmi = fillmissing(dataXTrain.bmi, 'linear', 'EndValues', 'nearest');
dataXTest.bmi = fillmissing(dataXTest.bmi, 'linear', 'EndValues', 'nearest');

% 4) Feature Selection
features_selection = {'gender', 'age', 'hypertension','heart_disease','avg_glucose_level','bmi','smoking_status','stroke'};
XTrain = dataXTrain(:, features_selection);
XTest = dataXTest(:, features_selection);

% 4) Normalize the avg_glucose_level using 'log1p'
XTrain.avg_glucose_level = log1p(XTrain.avg_glucose_level);
XTest.avg_glucose_level = log1p(XTest.avg_glucose_level);

% 5) One-hot Encoding 
categoricalVars = {'gender','smoking_status'};
for i = 1:length(categoricalVars)
    varName = categoricalVars{i};

    catTrainVar = categorical(XTrain.(varName));
    oneHot = dummyvar(catTrainVar);
    category = categories(catTrainVar);
    newColsTrain = array2table(oneHot, 'VariableNames', strcat(varName,'_',category));
    XTrain.(varName) = [];
    XTrain = [XTrain newColsTrain];

    catTestVar = categorical(XTest.(varName), category);
    oneHotTest = dummyvar(catTestVar);
    newColsTest = array2table(oneHotTest, 'VariableNames', strcat(varName, '_', category));
    XTest.(varName) = [];
    XTest = [XTest newColsTest];
end

XTrain.Properties.VariableNames = matlab.lang.makeValidName(XTrain.Properties.VariableNames);
XTest.Properties.VariableNames  = matlab.lang.makeValidName(XTest.Properties.VariableNames);
XTrainName = XTrain.Properties.VariableNames;
XTestName = XTest.Properties.VariableNames;

% 6) Cost Penalty
weights = ones(height(XTrain), 1);
weights(XTrain.stroke == 1) = 5;

% 7) Logistic Regression Model
predictors = XTrainName;
predictors(strcmp(predictors,'stroke')) = [];
formula = "stroke ~ " + strjoin(predictors, " + ");
mdl = fitglm(XTrain, formula,'Distribution','binomial','Weights',weights)

%----------------------Model Performance Visualizaion----------------------
% 8) Odds Ratios
coefs = mdl.Coefficients.Estimate;
odds_ratios = exp(coefs)

figure;
bar(odds_ratios);
xticklabels(mdl.CoefficientNames);
xtickangle(45)
grid on;
ylabel('Odds Ratio');
title('Feature Importance');

% 9) Confusion Matrix
prob = predict(mdl, XTest);
stroke_predict = round(prob);
stroke_true = XTest.stroke;
C = confusionmat(stroke_true, stroke_predict);

figure
matrix_labels = {'0','1'};
subplot(2,2,1)
cm = confusionchart(C,matrix_labels);
xlabel('Predicted')
ylabel('True')
title('Confusion Matrix for Stroke Prediction Outcome')

subplot(2,2,2);
cm2 = confusionchart(C,matrix_labels,'Normalization', 'total-normalized');
xlabel('Predicted')
ylabel('True')
title('Confusion Matrix for Stroke Prediction Outcome (Total %)')

subplot(2,2,3);
cm3 = confusionchart(C,matrix_labels,'Normalization', 'row-normalized');
xlabel('Predicted')
ylabel('True')
title('Confusion Matrix for Stroke Prediction Outcome (Row %)')

subplot(2,2,4);
cm4 = confusionchart(C,matrix_labels,'Normalization', 'column-normalized');
xlabel('Predicted')
ylabel('True')
title('Confusion Matrix for Stroke Prediction Outcome (Column %)')

TP = C(2,2);
FP = C(1,2);
FN = C(2,1);
TN = C(1,1);

% 10) Calculate accuracy, precision, recall and F_beta
accuracy = sum(diag(C))/sum(C,"all");
precision = TP / (TP + FP);
recall = TP / (TP + FN);
beta = 0.5;
F_beta = (1+ beta^2) * (precision * recall)/((precision*beta^2) + recall);

% Create table
metrics = {'Accuracy'; 'Precision'; 'Recall'; 'F_0.5'};
values = [accuracy; precision; recall; F_beta];
T = table(metrics, values);

% Display table
disp(T);

% 11) ROC plotting to find the Area Under the Curve
figure
subplot(1,2,1);
[FPR,TPR,T,AUC] = perfcurve(XTest.stroke, prob, 1);
plot(FPR, TPR, 'LineWidth', 2);
hold on;

xlabel('False Positive Rate');
ylabel('True Positive Rate');
title(['ROC Curve (AUC = ' num2str(AUC, '%.3f') ')']);
legend('Model','Random');
grid on;

subplot(1,2,2);
[precision, recall, ~, AUC_PR] = perfcurve(XTest.stroke, prob, 1, 'xCrit', 'reca', 'yCrit', 'prec');
plot(precision, recall, 'LineWidth', 2);
hold on;

xlabel('Recall');
ylabel('Precision');
title('Precision-Recall AUC');
legend('Model','Random');
grid on;


%----------------------Model Performance Visualizaion----------------------
