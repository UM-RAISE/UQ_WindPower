function [ k ] = kernel( x,y,sigma2 )
%KERNEL Summary of this function goes here
%   Detailed explanation goes here
k=exp(-((x-y)^2)/(2*sigma2));  

end

