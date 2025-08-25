function [ K ] = GenKernel( x,sigma2 )
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here

Ndata=length(x);

K=zeros(Ndata,Ndata);

for i=1:Ndata
        for j=1:Ndata
              %% Gaussian kernel
                K(i,j)=exp(-((x(i)-x(j))^2)/(2*sigma2));                
        end

end



end

