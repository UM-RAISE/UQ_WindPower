function [F] = computeF(X, Y, ntrain, sigma1, sigma2, gamma, gammafls)




%% fit power curve

X1=X(2:end);
X2=Y(1:end-1);

K1 = GenKernel(X1,sigma1);
K2 = GenKernel(X2,sigma2);

K=K1.*K2;

%ntr = 1440;
ntr = ntrain-1;
ntest = length(X)-1-ntr; % number of test
K0 = K(1:ntr, 1:ntr);

lookahead=1;

[py,alpha]=fcn_seq_arl(K, K0, X(2:end),Y(2:end),sigma2, gamma, gammafls,ntr,lookahead);

 F = zeros(ntest,1);
 F(2:ntest) =  py;
 
 
 

end

