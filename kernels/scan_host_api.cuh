#pragma once
struct ResidentJob27{
    std::shared_ptr<Buffer<uint8_t>> a,b;
};
int production_scan21(const std::string& dir,bool cpu,const std::string& results,int selected=-1,const std::string& mode="AUTO",const ResidentJob27* job=nullptr);
int queue_batch65(const std::vector<std::pair<unsigned,std::string>>& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode);
int queue_batch28(const std::vector<std::pair<unsigned,std::string>>& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode);
