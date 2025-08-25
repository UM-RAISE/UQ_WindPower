function [Error_theta_diag, Error_observation]=para_kal(R_data,R,number_train,nt1,nt2, t,dt,cutinspeed,ratedspeed,T0)
%R_data: observed wind speed
%R: observed power output
%number_train: size of training + validation set of the overall study (~70%)
%nt1: size of training set in each parameter estimatino step
%nt2: size of training set in this parameter estimation part
%t: window size for initial parameter estimation
%dt: interval size=1
%cutinspeed: cut in speed
%ratedspeed: rated speed
%T0: size of moving window for each parameter estiamtion step

speed=R_data(1:number_train);
energy=R(1:number_train);
nt2=nt2-nt1;
energy_max=max(energy(1:nt2));
energy_min=min([min(energy(1:nt2)),1]);
display(energy_min)
minrmse=energy_max;
count=0;
%% search a b c
for a=3:1:6
    for bx=3:1:6
        for c=3:1:6
            [s50, b50,rho50 ] = dykalfit( speed, nt1, t, dt,[10^(-a),10^(-bx)],10^(-c),T0 );
            %[s10, b10,rho10 ] = dykalfit( speed, nt1, t, dt,[10^(-a),10^(-bx)],10^(-c),T0/5 );
            %s=(s50+s10)/2;
            s=s50(nt1+1:end);
            b=b50(nt1+1:end);
            rho=rho50(nt1+1:end);
            e=energy(nt1+1:end);
            [ F, Fs, Fss, Ft, sigma_F] = computeFsFssFt_old( s, e, nt2,cutinspeed,ratedspeed );
            F=F.*(F>=energy_min)+energy_min*(F<energy_min);
            F_data=[F,Fs,Fss,Ft];
            %sigma_F=0;
            data_true=energy(nt2+dt+1:end);
            w=1;
            data_test_opt=[];
            for j=(nt2+2):(length(e)-dt)
                F=F_data(j-nt2,1);
                Fs=F_data(j-nt2,2);
                Fss=F_data(j-nt2,3);
                Ft=F_data(j-nt2,4);
                SF=sigma_F;
                if s(j)>ratedspeed || s(j)<cutinspeed
                    Fs=0;Fss=0;Ft=0;SF=0;
                end
                Fs=max([Fs,0]);
                x0=e(j);
                mu_energy=(Ft*1+b(j)*s(j)*Fs+1/2*rho(j)^2*s(j)^2*Fss)/x0;
                sigma_energy=(rho(j)*s(j)*Fs);
                sigma_energy=sqrt(sigma_energy^2+(SF^2*abs(Fs)^(1)))/x0;
                
                %para=[e(j);mu_energy;sigma_energy;dt;w;0;0];
                %[x,fval,exitflag]=fminsearch(@(x) foption(x,para),x0);
                %if exitflag==0 || w==1
                    %exitflag
                    x=x0*exp((mu_energy-sigma_energy^2/2)*dt);
                %end
                data_test_opt=[data_test_opt;x];
            end

            I1=find(data_test_opt>energy_max);
            data_test_opt(I1)=data_test_opt(I1)*0+energy_max;
            I2=find(data_test_opt<energy_min);
            data_test_opt(I2)=data_test_opt(I2)*0+energy_min;
            data_true=e(nt2+dt+2:end);
            rmse=sqrt(mean((data_true-data_test_opt).^2));
            if rmse<minrmse 
                minrmse=rmse;
                Error_theta_diag=[10^(-a),10^(-bx)];
                Error_observation=10^(-c);
            end
            count=count+1;
            display([count,rmse]);
        end
    end
end

    



end

