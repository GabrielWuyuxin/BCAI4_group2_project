# Reproduce the corresponding participant-centered report panel.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
source(file.path(dirname(normalizePath(script)), "within_person.R"))
run_correlation("06_heart_SB", "heart_exploration", "SB", "Exploration heart rate", "Next-screen SB", "-0.0800", "0.00000466", TRUE)
