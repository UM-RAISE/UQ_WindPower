function [F, Fs, Fss, Fp,Fpp,Ft,sigma_F ] = computeFsFssFt(X, Y, ntrain, sigma1, sigma2, gamma, gammafls)
% compute F_s, F_ss, F_t
% argument: X-wind speed, Y-power, ntrain-number of training, 
% sigma1, sigma2, gamma, gammafls are paremeters,
% X, Y are vector
% return: F_s-Fs, F_ss-Fss, F_t-Ft, F_P-Fp, F_PP-Fpp

%% fit power curve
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

%%
lookahead1=2;
[py_old,alpha_old]=fcn_seq_arl(K, K0, X(2:end),Y(2:end),sigma2, gamma, gammafls,ntr,lookahead1);
%%
alpha0 = alpha(1:(ntr-1));
alpha1 = alpha(ntr:(length(X1)-1));

[ D1_X1, D2_X1 ] = DerKernel( X1,sigma1 );
 
[ D1_X2, D2_X2 ] = DerKernel( X2,sigma2 );

 F = zeros(ntest,1);
 F(2:ntest) =  py;
 Fs = zeros(ntest,1);
 Fss = zeros(ntest,1);
 Ft = zeros(ntest,1);
  
 for k=1:ntest
     d1 = 0;
     d2 = 0;
     for i=1:(ntr-1)
         d1 = d1+alpha0(i)*D1_X1(ntr+k,i)*K2(ntr+k,i);
         d2 = d2+alpha0(i)*D2_X1(ntr+k,i)*K2(ntr+k,i);
     end
     Fs1(k) = d1;
     for j=1:(k-1)
         d1 = d1+alpha1(j)*D1_X1((ntr-1)+k,(ntr-1)+j)*K2((ntr-1)+k,(ntr-1)+j);
         d2 = d2+alpha1(j)*D2_X1((ntr-1)+k,(ntr-1)+j)*K2((ntr-1)+k,(ntr-1)+j);
     end
     Fs2(k) = d1-Fs1(k);
     Fs(k) = d1;
     Fss(k) = d2;
     
 end 
 
 
  Fp = zeros(ntest,1);
 Fpp = zeros(ntest,1);
for k=1:ntest
     d1 = 0;
     d2 = 0;
     for i=1:(ntr-1)
         d1 = d1+alpha0(i)*D1_X2(ntr+k,i)*K1(ntr+k,i);
         d2 = d2+alpha0(i)*D2_X2(ntr+k,i)*K1(ntr+k,i);
     end
     %Fs1(k) = d1;
     for j=1:(k-1)
         d1 = d1+alpha1(j)*D1_X2((ntr-1)+k,(ntr-1)+j)*K1((ntr-1)+k,(ntr-1)+j);
         d2 = d2+alpha1(j)*D2_X2((ntr-1)+k,(ntr-1)+j)*K1((ntr-1)+k,(ntr-1)+j);
     end
     %Fs2(k) = d1-Fs1(k);
     Fp(k) = d1;
     Fpp(k) = d2;
     
end 
 
 for k=3:ntest
     Ft(k) = py(k-1)-py_old(k-2);
 end

 sigma_F=0;
 %{
%Ytest=Y((ntr+1):end);
sigma_F=[];
%for k=3:ntest
%    sigma_F=[sigma_F,(Ytest(k)-F(k))/Ytest(k)/sqrt(k)];
%end
F0=[];d0=[];
for i=1:(ntr-1)
    c=0;
    for j=1:(ntr-1)
       c=c+alpha(j)*K(i+lookahead,j); 
    end
    d1 = 0;
    for j=1:(ntr-1)
         d1 = d1+alpha(j)*D1(i+lookahead,j);
    end
    %c0=min([c,100]);
    %if X(i+1)>x1 && X(i+1)<x2 && c<1.05*Y(i) && c>0.95*Y(i)
     %   sigma_F=[sigma_F,(Y(i+1)-c)/Y(i+1)/sqrt(i)];
        %sigma_F=[sigma_F,(Y(i+1)-c)/100/sqrt(i)];
    %end
    F0=[F0;min([c,100])];
    d0=[d0;d1];
end

F0=diff(F0);
P0=diff(Y(2:ntr));
de=P0-F0;
ds=[];
for i=1:ntr-2
    if abs(d0(i+1))>5 && X(i+2)>x1+0.5 && X(i+2)<x2-0.5 && d0(i+1)>0
        ds=[ds;de(i)/(abs(d0(i+1)))^(0.5)];
    end
end
%display(length(ds))
sigma_F=std(ds);
%display(de)
%display(std(sigma_F))

%sigma_F=std(sigma_F);

%}
end

