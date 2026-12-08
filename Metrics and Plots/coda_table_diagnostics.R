# Batch diagnostics for retained chains. No changes to the supplied samples.
args <- commandArgs(trailingOnly=TRUE)
if (!requireNamespace("coda", quietly=TRUE)) {
    stop("The R package coda is unavailable.")
}
input <- read.csv(args[1])
alpha <- as.numeric(args[3])
groups <- split(input$value, input$task_id)
rows <- lapply(names(groups), function(id) {
    x <- groups[[id]]
    status <- "unavailable"
    p <- start <- ess <- NA_real_
    note <- ""
    if (length(x) < 8L) {
        note <- "fewer than eight retained draws"
    } else if (any(!is.finite(x))) {
        note <- "nonfinite values; gaps were not compressed"
    } else if (all(x == x[1])) {
        status <- "constant"
        note <- "constant chain: stationarity and effective sample size unassessable"
    } else {
        chain <- coda::mcmc(x, start=1)
        hw <- tryCatch(suppressWarnings(coda::heidel.diag(chain, pvalue=alpha)),
                       error=function(e) {note <<- conditionMessage(e); NULL})
        if (!is.null(hw)) {
            p <- hw[1, "pvalue"]
            start <- hw[1, "start"]
            status <- if (is.na(hw[1, "stest"])) "unavailable" else
                      if (hw[1, "stest"] == 1) "passed" else "failed"
        }
        ess <- tryCatch(as.numeric(suppressWarnings(coda::effectiveSize(chain))),
                        error=function(e) {note <<- paste(note, conditionMessage(e)); NA_real_})
        if (!is.finite(ess)) ess <- NA_real_
    }
    data.frame(task_id=as.integer(id), stest=status, pvalue=p, start=start,
               ESS=ess, diagnostic_note=note)
})
write.csv(do.call(rbind, rows), args[2], row.names=FALSE, na="")
cat("coda", as.character(utils::packageVersion("coda")), "\n")
