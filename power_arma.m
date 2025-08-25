function [ data_test_opt ] = power_arma( R_data, R, number_train,dt,armadata )
%POWER_ARMA Summary of this function goes here
%   Detailed explanation goes here
%switch dataname
%    case 'DTE'
%        load dtearma
%        armaresult=DTEARMA;
%    case 'NT'
%        load ntarma
%        armaresult=NTARMA;
%    case 'NREL'
%        load nrelarma
%        armaresult=NRELARMA;
%end


speed=R_data;
energy=R;
T=length(energy);

X=speed;
Y=energy;
ntrain=number_train;

K = GenKernel(X,1.1);

ntr = ntrain;
ntest = length(X)-ntr; % number of test
K0 = K(1:ntr, 1:ntr);

gamma = 0.4;
gammafls=0.7;
lookahead=1;
sigma2=1.1^2;

x=X;y=Y;
Ndata=size(x,1);

%% find w0

Kg=K0+eye(ntr)/gamma;
a0=Kg\y(1:ntr);

%%
py=[];

for i=ntr+1:Ndata-lookahead

    xarma=armadata(i-ntr);
    
    yi=y(i);
    
    for j=1:i-1
         yi=yi-a0(j)*K(i,j);
    end
    
   
    alpha=yi/(K(i,j)+1/gammafls);

    a0=[a0; alpha];
    
    c=0;
    for j=1:i
       %c=c+a0(j)*K(i+lookahead,j); 
       c=c+a0(j)*kernel(xarma,x(j),sigma2);
    end

    py=[py ; c ];
end
%legend(str);
%[py,alpha]=fcn_seq_arl(K, K0, X,Y,sigma2, gamma, gammafls,ntr,lookahead);
data_test_opt=py(dt+1:end,1);
end

