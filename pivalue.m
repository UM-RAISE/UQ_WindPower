function [ A,B ] = pivalue( sigma, alpha0 )
%PIVALUE Summary of this function goes here
%   A+B=-2*sigma
%   Phi(B)-Phi(A)=1-alpha
A=[];
B=[];

k=length(alpha0);
for i=1:k
   alpha=alpha0(i);
   
   a1=-3-2*sigma;%B=3,Phi(B)-Phi(A)=1
   a2=-sigma;%B=-sigma,Phi(B)-Phi(A)=0
   c=(a1+a2)/2;
   pi=normcdf(-2*sigma-c)-normcdf(c);
   d=(1-alpha)-pi;
   while abs(d)>1e-8
       if d>0
           a2=c;
       else
           a1=c;
       end
       c=(a1+a2)/2;
       pi=normcdf(-2*sigma-c)-normcdf(c);
       d=1-alpha-pi;
   end
   A=[A;c];
   B=[B;-2*sigma-c];
end

end

