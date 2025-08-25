WFname={'OWEZ','EDP','DLB'};

for name=1:1
%clear;
%clc;
%close all;
%dataname='EDP';
dataname=WFname{name};

switch dataname
    case 'DTE' 
        load 1000data
        step=1000;
        R_data=mean(wind,2);
        cutinspeed=5;
        ratedspeed=10;
    case 'NT'
        load Nordtank_Data
        step=1800;
        R=Data(1:step,2);
        R_data=Data(1:step,1);
        cutinspeed=4.5;
        ratedspeed=18.5;
    case 'NREL'
        step=250;
        load 01062009.mat
        R_data=x2009_1_6(1:step,53);
        R=x2009_1_6(1:step,38);
        cutinspeed=5;
        ratedspeed=14;
    case 'OWEZ'
        load alldata_owez
        step=1000;
        R=R_owez(2851:2850+step);
        R_data=windspeed_adj_owez(2851:2850+step);
        cutinspeed=4;
        ratedspeed=15;
    case 'EDP' 
        load edpdata
        step=1000;
        R=power(6001:6000+step);
        R_data=mean(wind,2);
        R_data=R_data(6001:6000+step,:);
        cutinspeed=4;
        ratedspeed=13;
    case 'DLB' 
        load dlbdata
        step=650;
        R=power(1:step);
        R_data=mean(wind,2);
        R_data=R_data(1:step,:);
        cutinspeed=5;
        ratedspeed=13;
end
R=R.*(R>=1)+1*(R<1);
R=R*100/max(R);
number_train=floor(step*0.7*0.7);
number_validation=floor(step*0.7)-number_train;
number_test=step-number_train-number_validation;
energy=R;
speed=R_data;
energy_max=max(energy(1:number_train));
energy_min=min([min(energy(1:number_train)),1]);
dt=1;
t=10;
T=length(energy);
%alpha=0.73;

n=length(R);
rnndata50=[];rnndata73=[];rnndata27=[];

R_data=R_data';
R=R';
data=[R_data;R];
numTimeStepsTrain = number_train;


YPred=zeros(1,number_test);
YTest=data(2,number_train+number_validation+1:end);
mse_v=1e10;

tic
%% validation
for num_layer=3:5
    for num_node=75:25:150
        YPred_Validation=zeros(1,number_validation);
        YValidation=data(2,number_train+1:number_train+number_validation);
        
        numFeatures = 1;
        numResponses = 1;
        numHiddenUnits = num_node;
    switch num_layer
        case 3
    layers = [ ...
    sequenceInputLayer(numFeatures)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
        case 4
    layers = [ ...
    sequenceInputLayer(numFeatures)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
        case 5
    layers = [ ...
    sequenceInputLayer(numFeatures)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
    end

    options = trainingOptions('adam', ...
    'MaxEpochs',150, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.005, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',125, ...
    'LearnRateDropFactor',0.2, ...
    'Verbose',0);%,'Plots','training-progress');

for k=1:number_validation
    dataTrain = data(:,k:k-1+numTimeStepsTrain);
    %dataTest = data(2,numTimeStepsTrain+1:end);

    mu = mean(dataTrain,2);
    sig = std(dataTrain,0,2);

    dataTrainStandardized = (dataTrain - mu) ./ sig;

    XTrain = dataTrainStandardized(1,1:end-1);
    YTrain = dataTrainStandardized(2,2:end);
    
    net = trainNetwork(XTrain,YTrain,layers,options);

%    dataTestStandardized = (dataTest - mu) / sig;
 %   XTest = dataTestStandardized(1:end-1);
    net = predictAndUpdateState(net,XTrain);
    [net,YPred0] = predictAndUpdateState(net,YTrain(end));

%numTimeStepsTest = numel(XTest)+1;
%for i = 2:numTimeStepsTest
%    [net,YPred(:,i)] = predictAndUpdateState(net,YPred(:,i-1),'ExecutionEnvironment','cpu');
%end

    YPred_Validation(k)=sig(2)*YPred0 + mu(2);
    display([k,num_layer,num_node])
end
        error_validation=mean((YPred_Validation-YValidation).^2);
        if error_validation < mse_v
            layers_opt=layers;
            mse_v=error_validation;
            layers_spec=[num_layer,num_node];
        end
        
    end
end
timerVal_0 = toc;

%% test

tic
for k=1:number_test
    dataTrain = data(:,k+number_validation:k-1+number_validation+number_train);
    %dataTest = data(2,numTimeStepsTrain+1:end);

    mu = mean(dataTrain,2);
    sig = std(dataTrain,0,2);

    dataTrainStandardized = (dataTrain - mu) ./ sig;

    XTrain = dataTrainStandardized(1,1:end-1);
    YTrain = dataTrainStandardized(2,2:end);
    
    numFeatures = 1;
    numResponses = 1;
    numHiddenUnits = 100;

    layers = layers_opt;

    options = trainingOptions('adam', ...
    'MaxEpochs',250, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.005, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',125, ...
    'LearnRateDropFactor',0.2, ...
    'Verbose',0);%, ...
    %'Plots','training-progress');

    net = trainNetwork(XTrain,YTrain,layers,options);



%    dataTestStandardized = (dataTest - mu) / sig;
 %   XTest = dataTestStandardized(1:end-1);
    net = predictAndUpdateState(net,XTrain);
    [net,YPred0] = predictAndUpdateState(net,YTrain(end));

%numTimeStepsTest = numel(XTest)+1;
%for i = 2:numTimeStepsTest
%    [net,YPred(:,i)] = predictAndUpdateState(net,YPred(:,i-1),'ExecutionEnvironment','cpu');
%end

    YPred(k)=sig(2)*YPred0 + mu(2);
    k
end

timerVal = toc;
timecost=toc/number_test;
%YPred = sig*YPred + mu;
%rnndata50=YPred;
%rnndata73=YPred;
%rnndata27=YPred;
%s=strcat(dataname,'rnndata');
%save(s,'rnndata50','rnndata73','rnndata27')

%YTest = dataTest(1:end);
%pce = mean(abs(YPred-YTest),2)/2
pce=[0;0;0;0;0];
alpha=0.27;
pce(1)=mean((1-alpha).*(YPred-YTest).*(YPred>YTest)+...
        (alpha).*(YTest-YPred).*(YPred<YTest));
    alpha=0.5;
pce(2)=mean((1-alpha).*(YPred-YTest).*(YPred>YTest)+...
        (alpha).*(YTest-YPred).*(YPred<YTest));
    alpha=0.73;
pce(3)=mean((1-alpha).*(YPred-YTest).*(YPred>YTest)+...
        (alpha).*(YTest-YPred).*(YPred<YTest));
pce(4)= sqrt(mean((YPred-YTest).^2));
pce(5) = mean(abs(YPred-YTest));
s=strcat(dataname,'rnnw2p_mse');
%save(s,'YPred','YTest','pce','layers_spec','timecost')
plot([1:number_test],YPred,[1:number_test],YTest)
save('time_w2p.mat','timerVal_0','timerVal')
end
%{
%% MIN MAE
%% First
WFname={'OWEZ','EDP','DLB'};
for name=4:1:3
%clear;
%clc;
%close all;
%dataname='EDP';
dataname=WFname{name};

switch dataname
    case 'DTE' 
        load 1000data
        step=1000;
        R_data=mean(wind,2);
        cutinspeed=5;
        ratedspeed=10;
    case 'NT'
        load Nordtank_Data
        step=1800;
        R=Data(1:step,2);
        R_data=Data(1:step,1);
        cutinspeed=4.5;
        ratedspeed=18.5;
    case 'NREL'
        step=250;
        load 01062009.mat
        R_data=x2009_1_6(1:step,53);
        R=x2009_1_6(1:step,38);
        cutinspeed=5;
        ratedspeed=14;
    case 'OWEZ'
        load alldata_owez
        step=1000;
        R=R_owez(2851:2850+step);
        R_data=windspeed_adj_owez(2851:2850+step);
        cutinspeed=4;
        ratedspeed=15;
    case 'EDP' 
        load edpdata
        step=1000;
        R=power(6001:6000+step);
        R_data=mean(wind,2);
        R_data=R_data(6001:6000+step,:);
        cutinspeed=4;
        ratedspeed=13;
    case 'DLB' 
        load dlbdata
        step=650;
        R=power(1:step);
        R_data=mean(wind,2);
        R_data=R_data(1:step,:);
        cutinspeed=5;
        ratedspeed=13;
end
R=R.*(R>=1)+1*(R<1);
R=R*100/max(R);
number_train=floor(step*0.7*0.7);
number_validation=floor(step*0.7)-number_train;
number_test=step-number_train-number_validation;
energy=R;
speed=R_data;
energy_max=max(energy(1:number_train));
energy_min=min([min(energy(1:number_train)),1]);
dt=1;
t=10;
T=length(energy);
%alpha=0.73;

n=length(R);
rnndata50=[];rnndata73=[];rnndata27=[];

R_data=R_data';
R=R';
data=[R_data;R];
numTimeStepsTrain = number_train;


YPred=zeros(1,number_test);
YTest=data(2,number_train+number_validation+1:end);
mae_v=1e10;


%% validation
for num_layer=3:5
    for num_node=75:25:150
        YPred_Validation=zeros(1,number_validation);
        YValidation=data(2,number_train+1:number_train+number_validation);
        
        numFeatures = 1;
        numResponses = 1;
        numHiddenUnits = num_node;
    switch num_layer
        case 3
    layers = [ ...
    sequenceInputLayer(numFeatures)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
        case 4
    layers = [ ...
    sequenceInputLayer(numFeatures)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
        case 5
    layers = [ ...
    sequenceInputLayer(numFeatures)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numHiddenUnits)
    fullyConnectedLayer(numResponses)
    regressionLayer];
    end

    options = trainingOptions('adam', ...
    'MaxEpochs',250, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.005, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',125, ...
    'LearnRateDropFactor',0.2, ...
    'Verbose',0);

for k=1:number_validation
    dataTrain = data(:,k:k-1+numTimeStepsTrain);
    %dataTest = data(2,numTimeStepsTrain+1:end);

    mu = mean(dataTrain,2);
    sig = std(dataTrain,0,2);

    dataTrainStandardized = (dataTrain - mu) ./ sig;

    XTrain = dataTrainStandardized(1,1:end-1);
    YTrain = dataTrainStandardized(2,2:end);
    
    net = trainNetwork(XTrain,YTrain,layers,options);

%    dataTestStandardized = (dataTest - mu) / sig;
 %   XTest = dataTestStandardized(1:end-1);
    net = predictAndUpdateState(net,XTrain);
    [net,YPred0] = predictAndUpdateState(net,YTrain(end));

%numTimeStepsTest = numel(XTest)+1;
%for i = 2:numTimeStepsTest
%    [net,YPred(:,i)] = predictAndUpdateState(net,YPred(:,i-1),'ExecutionEnvironment','cpu');
%end

    YPred_Validation(k)=sig(2)*YPred0 + mu(2);
    display([k,num_layer,num_node])
end
        error_validation=mean(abs(YPred_Validation-YValidation));
        if error_validation < mae_v
            layers_opt=layers;
            mae_v=error_validation;
            layers_spec=[num_layer,num_node];
        end
        
    end
end


%% test

tic
for k=1:number_test
    dataTrain = data(:,k+number_validation:k-1+number_validation+number_train);
    %dataTest = data(2,numTimeStepsTrain+1:end);

    mu = mean(dataTrain,2);
    sig = std(dataTrain,0,2);

    dataTrainStandardized = (dataTrain - mu) ./ sig;

    XTrain = dataTrainStandardized(1,1:end-1);
    YTrain = dataTrainStandardized(2,2:end);
    
    numFeatures = 1;
    numResponses = 1;
    numHiddenUnits = 100;

    layers = layers_opt;

    options = trainingOptions('adam', ...
    'MaxEpochs',250, ...
    'GradientThreshold',1, ...
    'InitialLearnRate',0.005, ...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropPeriod',125, ...
    'LearnRateDropFactor',0.2, ...
    'Verbose',0);%, ...
    %'Plots','training-progress');

    net = trainNetwork(XTrain,YTrain,layers,options);



%    dataTestStandardized = (dataTest - mu) / sig;
 %   XTest = dataTestStandardized(1:end-1);
    net = predictAndUpdateState(net,XTrain);
    [net,YPred0] = predictAndUpdateState(net,YTrain(end));

%numTimeStepsTest = numel(XTest)+1;
%for i = 2:numTimeStepsTest
%    [net,YPred(:,i)] = predictAndUpdateState(net,YPred(:,i-1),'ExecutionEnvironment','cpu');
%end

    YPred(k)=sig(2)*YPred0 + mu(2);
    k
end

timerVal = toc;
timecost=toc/number_test;
%YPred = sig*YPred + mu;
%rnndata50=YPred;
%rnndata73=YPred;
%rnndata27=YPred;
%s=strcat(dataname,'rnndata');
%save(s,'rnndata50','rnndata73','rnndata27')

%YTest = dataTest(1:end);
%pce = mean(abs(YPred-YTest),2)/2
pce=[0;0;0;0;0];
alpha=0.27;
pce(1)=mean((1-alpha).*(YPred-YTest).*(YPred>YTest)+...
        (alpha).*(YTest-YPred).*(YPred<YTest));
    alpha=0.5;
pce(2)=mean((1-alpha).*(YPred-YTest).*(YPred>YTest)+...
        (alpha).*(YTest-YPred).*(YPred<YTest));
    alpha=0.73;
pce(3)=mean((1-alpha).*(YPred-YTest).*(YPred>YTest)+...
        (alpha).*(YTest-YPred).*(YPred<YTest));
pce(4)= sqrt(mean((YPred-YTest).^2));
pce(5) = mean(abs(YPred-YTest));
s=strcat(dataname,'rnnw2p_mae');
save(s,'YPred','YTest','pce','layers_spec','timecost')
plot([1:number_test],YPred,[1:number_test],YTest)

end
%}