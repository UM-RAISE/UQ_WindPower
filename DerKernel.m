function [ D1, D2 ] = DerKernel( x,sigma2 )
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here

Ndata=length(x);

D1=zeros(Ndata,Ndata);
D2=zeros(Ndata,Ndata);

for i=1:Ndata
        for j=1:Ndata
              %% Gaussian kernel
                D1(i,j)= -exp(-(x(i)-x(j))^2/(2*sigma2))*(x(i)-x(j))/sigma2;
                D2(i,j)= -exp(-(x(i)-x(j))^2/(2*sigma2))*(1/sigma2-(1/(sigma2^2))*(x(i)-x(j))^2);
        end

end



end
