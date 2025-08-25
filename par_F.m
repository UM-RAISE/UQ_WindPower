function [sigma1, sigma2, gamma, gammafls] = par_F(X,Y,ntrain)

output=[0.1,0.1,0.1,0.1];
min_error=1e10;
i=0;

for sigma1=3:1:8
    for sigma2=4000:500:7500
        for gamma=0.1:0.3:3
            for gammafls=0.1:0.3:2

F=computeF(X, Y, ntrain, sigma1, sigma2, gamma, gammafls);
F=F(2:end);
y0=Y(ntrain+2:end);
error=mean((F(:)-y0(:)).^2);

if error<min_error
    min_error=error;
    output=[sigma1, sigma2, gamma, gammafls];
end

i=i+1;
display([i,error,sigma1, sigma2, gamma, gammafls])

            end
        end
    end
end
sigma1=output(1);
sigma2=output(2);
gamma=output(3);
gammafls=output(4);

%% second search
sigma1_min=output(1)-1;
sigma2_min=output(2)-300;
gamma_min=max([output(3)-0.3,0.1]);
gammafls_min=max([output(4)-0.3,0.1]);
sigma1_max=output(1)+1;
sigma2_max=output(2)+300;
gamma_max=output(3)+0.3;
gammafls_max=output(4)+0.3;

for sigma1=sigma1_min:0.2:sigma1_max
    for sigma2=sigma2_min:100:sigma2_max
        for gamma=gamma_min:0.1:gamma_max
            for gammafls=gammafls_min:0.1:gammafls_max

F=computeF(X, Y, ntrain, sigma1, sigma2, gamma, gammafls);
F=F(2:end);
y0=Y(ntrain+2:end);
error=mean((F(:)-y0(:)).^2);

if error<min_error
    min_error=error;
    output=[sigma1, sigma2, gamma, gammafls];
end

i=i+1;
display([i,error,sigma1, sigma2, gamma, gammafls])

            end
        end
    end
end
sigma1=output(1);
sigma2=output(2);
gamma=output(3);
gammafls=output(4);



end

