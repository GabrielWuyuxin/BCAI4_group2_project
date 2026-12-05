# Reproduce the corresponding participant-centered report panel.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "within_person.R"))
run_correlation("02_heart_performance", "heart_exploration", "performance", "Exploration heart rate", "Next-screen performance", "-0.8292", "0.000128", FALSE)
