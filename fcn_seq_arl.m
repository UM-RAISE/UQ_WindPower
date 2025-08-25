function [py,a0]=fcn_seq_arl(K, K0, x,y,sigma2, gamma, gammafls,ntr,lookahead)

Ndata=size(x,1);

%% find w0
% K=zeros(ntr,ntr);
% for i=1:ntr
%     for j=1:ntr
%         K(i,j)=kij(x(i,:),x(j,:),sigma2);
%     end
% end

Kg=K0+eye(ntr)/gamma;
a0=Kg\y(1:ntr);

%%

% if ifplot==true
%  figure;
%  hold all;
% end

py=[];
% minx=min(x(1:ntr,1));
% maxx=max(x(1:ntr,1));
for i=ntr+1:Ndata-lookahead
 
    yi=y(i);
    
    for j=1:i-1
         yi=yi-a0(j)*K(i,j);
    end
    
   
    alpha=yi/(K(i,j)+1/gammafls);
    
%     if K(i,j) ~= kij(x(i,:), x(j,:), sigma2)
%         ss=1
%     end
    
    a0=[a0; alpha];
    
    c=0;
    for j=1:i
       c=c+a0(j)*K(i+lookahead,j); 
%          if K(i+lookahead,j) ~= kij(x(i++lookahead,:), x(j,:), sigma2)
%         ss=1;
%     end
    end

    py=[py ; c ];
    
    %plot to see the change in regression curve
%     if mod(i,200)==0 && ifplot
%         tc=[];
%         for z=2.5:0.1:16
%             c=0;
%             for j=1:i
%                 c=c+a0(j)*kij(x(j,:),z,sigma2);
%             end
%             if c<0
%                c=0; 
%             end
%             tc=[tc;c];
%         end
%         plot(2.5:0.1:16,tc);
%     end
%if (mod(i,700)==0 || mod(i,1300)==0) && i<1400  && ifplot   %% For flapwise
%   if (mod(i,700)==0 )  && ifplot 
% %     if i<1000
% %         figure
% %         hold all;
% %         plot(x(501:700,1),y(501:700,1),'MarkerFaceColor',[0 0 1],'MarkerSize',5,'Marker','o','LineStyle','none');
% %     else 
% %         figure
% %         hold all;
% %         plot(x(1101:1400,1),y(1101:1400,1),'MarkerFaceColor',[0 0.498039215803146 0],'MarkerSize',5,'Marker','^','LineStyle','none');
% %     end
% 
%         tc=[];
%         for z=2:0.1:16.2  %for flap
%          %   for z=3:0.1:12  %for wind
%             c=0;
%             for j=1:i
%                 c=c+a0(j)*kij(x(j,:),z,sigma2);
%             end
%             if c<0 && less==1
%                c=0; 
%             end
%             tc=[tc;c];
%         end
%         plot(2:0.1:16.2,tc);   %for flap
%         % plot(3:0.1:12, tc) %for wind
%     end
end
%legend(str);
end