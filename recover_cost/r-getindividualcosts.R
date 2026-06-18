# ViaStructural
# Local
# Given the objective values computed by dcgf and combined by svf
# Estimate individual-level parameters

library(data.table)
library(tictoc)
library(plyr)
library(yaImpute)
library(truncnorm)

firstone <- 1L

## Estimated population parameter
p.beta <- 0.95 # 0.92 # 0.94 # 0.93 # (discount factor)
p.mean <- 0.5 # 1.3371 # 0.8 # 1.4 # (mean of cost distribution)
p.sigma <- 0.5 # 0.9035 # 1.2 # 1.6 # (sd of cost distribution)

c.upper <- 5L # maximum cost
n.sim <- 100L # number of simulations
c.seed <- 1 # random seed

# Simulated quitting decisions for each driver-date
## drv_id, date, hour, minute, location, decision (uber vs quit), got a ride of not (all false), beta, sigma, cost, seed
## given beta (0.84, 0.96)
## given sigma (0.01 to 1.8)
## given cost (0.2 to 2), seed (2-6)
sim.quit <- readRDS("../results/simquit_2_6.Rds")
# summary(sim.quit)

## Key data
offers <- readRDS("../data/via/offers_201707.Rds") # offers + time they started/joined
decisions <- readRDS("../data/via/decisions_201707.Rds") # actual decisions, time and locations joined/quitted
offers <- offers[wd < 6,] # only keep weekdays
decisions <- decisions[wd < 6,] # only keep weekdays

# ================================================================
# Recover the individual cost
# ================================================================
set.seed(c.seed)

for(c.id in unique(decisions[drv_id != 13596,]$drv_id)) { # decisions[drv_id > 13596,]

# c.id <- 17
  print(c.id)

c.draws <- data.table(r = 1:n.sim)
c.draws$cost <- rtruncnorm(n.sim, a=0, b=c.upper, mean = p.mean, sd = p.sigma)
hist(c.draws$cost)

# I need to change this to also interpolate beta
c.sq <- simqqq[drv_id == c.id & beta == p.beta, .(date, h, m, l, beta, sigma, cost, seed)]
table(c.sq$cost)

# For each draw, compute: P(decisions | x, cost)
## Find the closest points
c.min <- min(c.sq$cost)
c.max <- max(c.sq$cost)

s.cost <- sort(unique(c.sq$cost))
knn.out <- ann(as.matrix(s.cost), as.matrix(c.draws$cost), k=2, verbose = F)

c.draws$c1 <- s.cost[knn.out$knnIndexDist[,1]]
c.draws$c2 <- s.cost[knn.out$knnIndexDist[,2]]

c.draws$wc1 <- 1/(knn.out$knnIndexDist[,3] + 0.000001)
c.draws$wc2 <- 1/(knn.out$knnIndexDist[,4] + 0.000001)
c.draws$sum_weights <- c.draws$wc1 + c.draws$wc2

c.draws$wc1 <- c.draws$wc1/(c.draws$sum_weights)
c.draws$wc2 <- c.draws$wc2/(c.draws$sum_weights)
c.draws[, sum_weights := NULL]
rm(knn.out)

c.draws[cost <= c.min, c1 := c.min]
c.draws[cost <= c.min, c2 := c.min]
c.draws[cost >= c.max, c1 := c.max]
c.draws[cost >= c.max, c2 := c.max]

c.draws[cost <= c.min, wc1 := 1]
c.draws[cost <= c.min, wc2 := 0]
c.draws[cost >= c.max, wc1 := 1]
c.draws[cost >= c.max, wc2 := 0]

# Now, for each of the vector s.cost, compute P(decisions | x_i, s.cost)
## true decision
c.dec <- decisions[drv_id == c.id,]
c.probs <- data.table(cost = s.cost, p = 1)

for(j in 1:nrow(c.probs)) { # for each cost in the simulated vector
  for(c.date in unique(as.character(c.dec$date))) {
    # for each date
    print(c.date)
    print(nrow(c.sq[date == c.date & cost == s.cost[j],]))
    c.probs$p[j] <- c.probs$p[j]*(nrow(c.sq[date == c.date & cost == s.cost[j] & h == c.dec[date == c.date, h_quit],])/nrow(c.sq[date == c.date & cost == s.cost[j],]))
  }
}

# ALERT if there's no prob
if(is.nan(sum(c.probs$p)) | sum(c.probs$p) == 0) {
  print("ALERT! NO TRUE OUTCOME SIMULATED!")
}

c.draws <- merge(c.draws, c.probs[, .(c1 = cost, p1 = p)], by = "c1", all.x = T)
c.draws <- merge(c.draws, c.probs[, .(c2 = cost, p2 = p)], by = "c2", all.x = T)

# Compute weight for each draw
c.draws[, w := wc1*p1 + wc2*p2]
sum.w <- sum(c.draws$w)
summary(c.draws$w)

if(!is.nan(sum.w) & sum.w > 0) {
  c.draws[, w.cost := w*cost/sum.w]
  mean.cost <- sum(c.draws$w.cost)
} else {
  mean.cost <- -1
}

# Record the results
# We want: driver ID, mean cost, sum w
if(firstone == 1) {
  firstone <- 0
  e.mean <- data.table(drv_id = c.id, m.cost = mean.cost, sw = sum.w)
} else {
  e.mean <- rbind(e.mean, data.table(drv_id = c.id, m.cost = mean.cost, sw = sum.w))
}

saveRDS(e.mean, paste("emeans_", p.beta, "_", p.mean, "_", p.sigma, ".Rds",sep=""))

}




# ANALYZE THE RESULTS
# ================================================================================

{
  e.mean <- readRDS("emeans2.Rds") # from ABC/exhaustive (September 2020)
  e.mean <- readRDS("emeans3.Rds") # from more exhaustive (April 2021)
  e.mean <- readRDS("emeans_0.95_0.5_0.5.Rds") # July 2021
  
  table(e.mean$m.cost >= 0)
  hist(e.mean[m.cost >= 0,]$m.cost, nclass=50, xlab="Individual Cost", main="")
  # abline(v=2.1)
  
  # What are some different things among the two groups
  e.mean[, c.bin := ifelse(m.cost < 0, "none", ifelse(m.cost < 1, "low", "high"))] # 1.5
  table(e.mean$c.bin)
  
  em <- unique(e.mean[c.bin != "none",]) # can i say anything about the two groups?
  table(em$c.bin)
  
  # drivers <- readRDS("../drivers.Rds")
  drivers[, drv_id := as.integer(as.character(drv_id))]
  drivers <- drivers[!is.na(daysperweek),]
  em <- merge(em, drivers, by = "drv_id", all.x = T)
  
  # em <- em[!(vtype %in% c("van5", "van6")),]
  
  # adding in average weekday offers
  ddf[, drv_id := as.integer(as.character(drv_id))]
  em <- merge(em, ddf[day < 6, .(mean.offer = mean(off_hour, na.rm=T)), by = drv_id], by = "drv_id", all.x = T)
  
  # saveRDS(em, "../em_0.95_0.5_0.5.Rds") 
  
  table(em[c.bin == "high", vtype])/nrow(em[c.bin == "high",])
  table(em[c.bin == "low", vtype])/nrow(em[c.bin == "low",])
  
  plot(density(em[c.bin == "high", mean.offer]), ylim=c(0,0.18)) # high
  lines(density(em[c.bin == "low", mean.offer]), lty=2)
  t.test(em[c.bin == "high", mean.offer], em[c.bin == "low", mean.offer], paired = F)
  
  table(em[vtype == "sedan3", c.bin])/nrow(em[vtype == "sedan3",])
  table(em[vtype == "suv3", c.bin])/nrow(em[vtype == "suv3",])
  table(em[vtype == "suv4", c.bin])/nrow(em[vtype == "suv4",])
  table(em[vtype == "suv5", c.bin])/nrow(em[vtype == "suv5",])
  table(em[vtype == "van5", c.bin])/nrow(em[vtype == "van5",])
  table(em[vtype == "van6", c.bin])/nrow(em[vtype == "van6",])
  
  summary(em[c.bin == "high",])
  summary(em[c.bin == "low",])
  
  t.test(em[c.bin == "high", m.cost], em[c.bin == "low", m.cost], paired = F, alternative = "greater") # mean cost for high > low?
  t.test(em[c.bin == "high", hoursperday], em[c.bin == "low", hoursperday], paired = F, alternative = "less") # high cost drives for slightly SHORTER hour (p = 0.1)
  
  t1 <- ddf[day < 6, .(drove.wd = mean(drove)), by = .(drv_id)]
  t2 <- ddf[day > 5, .(drove.we = mean(drove)), by = .(drv_id)]
  tmp <- ddf[drove > 0, .(hoursperweek = sum(hrs_today)), by = .(drv_id, week)]
  tmp <- tmp[, .(weeklyhours = mean(hoursperweek)), by = .(drv_id)]
  
  em <- merge(em, ddf[day < 6, .(drove.wd = mean(drove)), by = .(drv_id)], by = "drv_id", all.x = T)
  em <- merge(em, ddf[day > 5, .(drove.we = mean(drove)), by = .(drv_id)], by = "drv_id", all.x = T)
  em <- merge(em, tmp, by = "drv_id", all.x = T)
  # saveRDS(em, "../em3.Rds")
  saveRDS(em, "../em_202107.Rds")
}

tmp <- fl[!is.na(z0), .(n = length(z1)), by = .(drv_id, z0)] # n = number of different qutting locations by driver and starting location
tmp[, maxn := max(n), by = drv_id] # max number of zones by driver
tmp[n == maxn,] # ?

tmp2 <- fl[, .(nl = length(z1)), by = z0]
tmp <- merge(tmp, tmp2, by = "z0", all.x = T)

em[, .(mean(drove.wd), mean(drove.we)), by = c.bin] # not very different

tmp <- tmp[n == maxn,]
tmp[, maxnl := max(nl), by = drv_id]
tmp <- tmp[nl == maxnl,]

em <- merge(em, tmp[, .(drv_id, z0)], by = "drv_id", all.x = T)
em <- merge(em, zonemaps[, .(z0 = z, nb)], by = "z0", all.x=T) # most popular location to start

t.test(em[c.bin == "high", weeklyhours], em[c.bin == "low", weeklyhours], paired = F) # no diff

sort(table(em[c.bin == "high", nb])/nrow(em[c.bin == "high",]), decreasing = T) # top neighborhood for HIGH
sort(table(em[c.bin == "high", z0])/nrow(em[c.bin == "high",]), decreasing = T)
# high cost, start at lenox hill west, east village, tribeca, east harlem north, UWS, east harlem south

# Central Harlem, Lenox Hill West, East Harlem North, Little Italy/NoLita, LES, Morningside Hights, Upper West Side North, East Chelsea

sort(table(em[c.bin == "low", nb])/nrow(em[c.bin == "low",]), decreasing = T)
sort(table(em[c.bin == "low", z0])/nrow(em[c.bin == "low",]), decreasing = F)
# 11% East Village, Lenox Hill West, Central Harlem, TriBeCa/Civic Center



tmp <- fl2[!is.na(nb0), .(n = length(nb1)), by = .(drv_id, nb0)]
tmp[, maxn := max(n), by = drv_id]
tmp[n == maxn,]

tmp2 <- fl2[, .(nl = length(nb1)), by = nb0]
tmp <- merge(tmp, tmp2, by = "nb0", all.x = T)

tmp <- tmp[n == maxn,]
tmp[, maxnl := max(nl), by = drv_id]
tmp <- tmp[nl == maxnl,]

em <- merge(em, tmp[, .(drv_id, nb0)], by = "drv_id", all.x = T)
em <- merge(em, unique(zonemaps[, .(nb0 = nbid, nb)]), by = "nb0", all.x = T)


sort(table(em[c.bin == "high", nb])/nrow(em[c.bin == "high",]), decreasing = T)
# high cost, start at lenox hill west, east village, tribeca, east harlem north, UWS, east harlem south

sort(table(em[c.bin == "low", nb])/nrow(em[c.bin == "low",]), decreasing = T)


plot(density(em[c.bin == "high", mean.offer - 3*m.cost]), ylim=c(0,0.18)) # high
lines(density(em[c.bin == "low", mean.offer - 3*m.cost]), lty=2)
# Those with lower cost, on average get lower offers, but will have higher net pay

t.test(em[c.bin == "high", mean.offer - 3*m.cost], em[c.bin == "low", mean.offer - 3*m.cost], paired = F)


table(em[vtype=="sedan3", c.bin])/nrow(em[vtype=="sedan3",])
table(em[vtype=="suv3", c.bin])/nrow(em[vtype=="suv3",])
table(em[vtype=="suv4", c.bin])/nrow(em[vtype=="suv4",])
table(em[vtype=="suv5", c.bin])/nrow(em[vtype=="suv5",])

table(em[vtype=="van5", c.bin])/nrow(em[vtype=="van5",])
table(em[vtype=="van6", c.bin])/nrow(em[vtype=="van6",])




sort(unique(em$m.cost))
saveRDS(sort(unique(em$m.cost)), "../data/cfcosts_202107.Rds")
